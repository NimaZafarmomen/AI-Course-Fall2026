"""Backward SAM2 propagation from reviewed FIgLib seed boxes; see SAM2_RUN.md."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

WEEK = Path(__file__).resolve().parents[1]
REPO = WEEK.parent
META = REPO / 'wildfire_week3/week3_a100/metadata'
FRAME = re.compile(r'^(\d{10})_([+-]\d+)\.(jpg|jpeg)$', re.I)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def load_seeds(paths, mapping, excluded, allow_flagged=False):
    selected, skipped = {}, []
    for path in paths:
        for seed in json.loads(path.read_text(encoding='utf-8'))['annotations']:
            seq = seed['sequence_id']
            reason = None
            if seq in excluded:
                reason = 'excluded_sequence'
            elif seq not in mapping or mapping[seq]['split'] not in ('train', 'val'):
                reason = 'not_train_or_validation'
            elif seed.get('status') != 'labeled' or not seed.get('seed_image_id') or not seed.get('reviewed'):
                reason = 'not_completed_reviewed_seed'
            elif (seed.get('quality_flags') or seed.get('quality_review_required')) and not allow_flagged:
                reason = 'quality_flag_requires_explicit_opt_in'
            if reason:
                skipped.append({'sequence_id': seq, 'reason': reason, 'file': str(path)})
                continue
            if any(seed[k] != mapping[seq][k] for k in ('event_id', 'split')):
                raise ValueError(f'Seed disagrees with current split map: {seq}')
            image_id = seed['seed_image_id']
            prefix, relative = image_id.split(':', 1)
            if prefix != 'figlib' or len(Path(relative).parts) != 2 or Path(relative).parts[0] != seq:
                raise ValueError(f'Invalid FIgLib seed ID: {image_id}')
            match = FRAME.fullmatch(Path(relative).name)
            if not match or int(match[2]) < 0:
                raise ValueError(f'Invalid seed timestamp: {image_id}')
            box = seed.get('bbox_xyxy_original_pixels')
            if not box or len(box) != 4 or not all(math.isfinite(x) for x in box):
                raise ValueError(f'Invalid seed box: {image_id}')
            if not (0 <= box[0] < box[2] <= seed['width'] and 0 <= box[1] < box[3] <= seed['height']):
                raise ValueError(f'Seed box outside image: {image_id}')
            if seq in selected:
                prior = selected[seq]
                if prior['seed_image_id'] != image_id or prior['bbox_xyxy_original_pixels'] != box:
                    raise ValueError(f'Conflicting seeds for {seq}; resolve exports first')
            else:
                selected[seq] = dict(seed, seed_export=str(path))
    return [selected[k] for k in sorted(selected)], skipped


def frame_list(root, seed):
    folder = root / seed['sequence_id']
    seed_path = folder / seed['seed_image_id'].rsplit('/', 1)[1]
    match = FRAME.fullmatch(seed_path.name)
    seed_ts, seed_offset = int(match[1]), int(match[2])
    frames = []
    for path in folder.iterdir():
        m = FRAME.fullmatch(path.name)
        if m and 0 <= int(m[2]) <= seed_offset and int(m[1]) <= seed_ts:
            frames.append((int(m[1]), int(m[2]), path.resolve()))
    frames.sort()
    if not frames or frames[-1][2] != seed_path.resolve():
        raise ValueError(f'Seed missing or not latest selected frame: {seed_path}')
    if len({f[0] for f in frames}) != len(frames):
        raise ValueError(f'Duplicate timestamps in {folder}')
    if any(a[1] >= b[1] for a, b in zip(frames, frames[1:])):
        raise ValueError(f'Offsets disagree with chronological ordering: {folder}')
    return frames


def mask_measurements(logits, confidence, min_pixels, min_fraction, min_side):
    """Pure CPU measurements; bounds are xyxy with exclusive upper corners."""
    import numpy as np
    if not math.isfinite(confidence) or not np.isfinite(logits).all():
        raise ValueError('Non-finite SAM2 output')
    mask = logits > 0
    ys, xs = np.nonzero(mask)
    area = len(xs)
    box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if area else None
    reason = None
    if confidence < 0.5:
        reason = 'low_confidence'
    if box is None:
        reason = reason or 'empty_mask'
    elif area < max(min_pixels, math.ceil(min_fraction * mask.size)) or min(box[2]-box[0], box[3]-box[1]) < min_side:
        reason = reason or 'mask_too_small'
    return box, area, reason


def object_confidence(state, frame_index):
    """SAM2 stores objectness internally; fail explicitly on incompatible APIs."""
    import torch
    outputs = state['output_dict_per_obj'][0]
    record = outputs['cond_frame_outputs'].get(frame_index)
    if record is None:
        record = outputs['non_cond_frame_outputs'].get(frame_index)
    if record is None or 'object_score_logits' not in record:
        raise RuntimeError('Installed SAM2 lacks per-frame object_score_logits; see SAM2_RUN.md')
    return float(torch.sigmoid(record['object_score_logits'].float()).reshape(-1)[0].item())


def run_sequence(seed, frames, predictor, args, config, human_box_ids):
    import numpy as np
    from PIL import Image, ImageDraw
    import torch
    output = args.output / seed['sequence_id']
    output.mkdir(parents=True, exist_ok=True)
    lock = output / '.lock'
    # Exclusive claim prevents two jobs writing one sequence. A crashed job may
    # leave this file; inspect the job before removing its stale lock manually.
    with lock.open('x') as stream:
        stream.write(f'pid={os.getpid()} job={os.getenv("SLURM_JOB_ID", "local")}\n')
    try:
        config_path = output / 'run_config.json'
        if config_path.exists() and json.loads(config_path.read_text()) != config:
            raise ValueError('Output belongs to different settings; choose a new --output')
        write_json(config_path, config)
        if (output / 'completion.json').exists():
            old = json.loads((output / 'completion.json').read_text())
            if old['config'] != config:
                raise ValueError('Output belongs to different settings; choose a new --output')
            print(f'Skipping completed {seed["sequence_id"]}', flush=True)
            return
        # Validate every image before accepting any labels. Numeric symlinks
        # satisfy SAM2's JPEG-directory loader without copying large images.
        frame_hashes = []
        for _, _, path in frames:
            with Image.open(path) as image:
                if image.size != (seed['width'], seed['height']):
                    raise ValueError(f'Camera resolution changed: {path}')
            frame_hashes.append(digest(path))
        if frame_hashes[-1] != seed['image_sha256']:
            raise ValueError('Seed image bytes differ from human annotation export')
        (output / 'annotated').mkdir(exist_ok=True)
        work_parent = args.work_dir or args.output / '_work'
        work_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='sam2_', dir=work_parent) as staging:
            for i, (_, _, path) in enumerate(frames):
                (Path(staging) / f'{i:06d}.jpg').symlink_to(path)
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                state = predictor.init_state(video_path=staging, offload_video_to_cpu=True,
                                             offload_state_to_cpu=True, async_loading_frames=False)
                last = len(frames)-1
                predictor.add_new_points_or_box(state, frame_idx=last, obj_id=1,
                                                box=np.asarray(seed['bbox_xyxy_original_pixels'], dtype=np.float32))
                # Forward is equivalent for a one-frame sequence; SAM2 skips
                # reverse propagation when the start index is zero.
                iterator = predictor.propagate_in_video(state, start_frame_idx=last, reverse=last > 0)
                count = accepted_count = 0
                stop = 'earliest_available_nonnegative_frame'
                with (output / 'frames.jsonl').open('w', encoding='utf-8') as stream:
                    for index, object_ids, masks in iterator:
                        ts, offset, path = frames[index]
                        if list(object_ids) != [1]:
                            raise RuntimeError('Expected exactly one tracked seed object')
                        logits = masks[0, 0].detach().float().cpu().numpy()
                        confidence = object_confidence(state, index)
                        box, area, reason = mask_measurements(logits, confidence, args.min_mask_pixels,
                                                              args.min_mask_fraction, args.min_box_side)
                        image_id = f'figlib:{seed["sequence_id"]}/{path.name}'
                        accepted = reason is None
                        row = dict(image_id=image_id, sequence_id=seed['sequence_id'], event_id=seed['event_id'],
                                   split=seed['split'], image_path=str(path), image_sha256=frame_hashes[index],
                                   timestamp_utc=ts, minutes_since_visible_plume=offset/60,
                                   confidence=confidence, confidence_type='sigmoid_sam2_object_score_logit_uncalibrated',
                                   candidate_box=box, boxes=[box] if accepted else [], mask_area_pixels=area,
                                   accepted=accepted, stop_reason=reason, seed_image_id=seed['seed_image_id'],
                                   human_seed_box=seed['bbox_xyxy_original_pixels'] if index == last else None,
                                   has_human_box=image_id in human_box_ids or index == last,
                                   label_source='sam2_seed_mask' if index == last else 'sam2_backward_propagation')
                        stream.write(json.dumps(row, allow_nan=False) + '\n')
                        stream.flush()
                        with Image.open(path) as image:
                            image = image.convert('RGB')
                            draw = ImageDraw.Draw(image)
                            if accepted:
                                draw.rectangle(box, outline='lime', width=4)
                            if index == last:
                                draw.rectangle(seed['bbox_xyxy_original_pixels'], outline='cyan', width=3)
                            draw.text((12, 12), f't={offset/60:.2f} min | confidence={confidence:.3f} | {reason or "accepted"}', fill='yellow', stroke_width=1, stroke_fill='black')
                            image.save(output / 'annotated' / path.name, quality=90)
                        if args.save_masks and accepted:
                            (output / 'masks').mkdir(exist_ok=True)
                            Image.fromarray((logits > 0).astype('uint8') * 255).save(output / 'masks' / (path.stem + '.png'))
                        count += 1
                        accepted_count += accepted
                        if reason or offset == 0:
                            stop = reason or 'reached_t0'
                            break
                del iterator, state
        write_json(output / 'completion.json', dict(config=config, seed=seed, attempted=count,
                                                     accepted=accepted_count, stop_reason=stop))
        print(f'{seed["sequence_id"]}: {accepted_count}/{count} accepted; {stop}', flush=True)
    finally:
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images-root', type=Path, required=True, help='Directory containing FIgLib sequence folders')
    parser.add_argument('--seeds', nargs='+', type=Path, default=sorted(WEEK.glob('week4_seed_boxes_part*.json')))
    parser.add_argument('--split-map', type=Path, default=META/'event_map_included298_resolved.csv')
    parser.add_argument('--excluded', type=Path, default=META/'excluded_sequences.csv')
    parser.add_argument('--human-manifest', type=Path, default=META/'all_frames.jsonl')
    parser.add_argument('--output', type=Path, default=WEEK/'outputs/sam2_backward')
    parser.add_argument('--checkpoint', type=Path, help='Pre-downloaded HF checkpoint; recommended for offline jobs')
    parser.add_argument('--model-id', default='facebook/sam2.1-hiera-large')
    parser.add_argument('--revision', default='main', help='HF revision, resolved and logged when downloading')
    parser.add_argument('--model-config', default='configs/sam2.1/sam2.1_hiera_l.yaml')
    parser.add_argument('--min-mask-pixels', type=int, default=64)
    parser.add_argument('--min-mask-fraction', type=float, default=0.00001)
    parser.add_argument('--min-box-side', type=int, default=3)
    parser.add_argument('--allow-flagged-seeds', action='store_true')
    parser.add_argument('--save-masks', action='store_true')
    parser.add_argument('--work-dir', type=Path)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--dry-run', action='store_true', help='Validate seed metadata and frame selection without SAM2 or GPU')
    args = parser.parse_args()
    if not args.seeds or not 0 <= args.shard_index < args.num_shards or args.limit < 0:
        parser.error('Invalid seeds, shard index/count, or limit')
    if args.min_mask_pixels < 1 or args.min_box_side < 1 or not 0 <= args.min_mask_fraction <= 1:
        parser.error('Invalid minimum size thresholds')
    with args.split_map.open() as stream:
        mapping_rows = list(csv.DictReader(stream))
    mapping = {r['sequence_id']: r for r in mapping_rows}
    with args.excluded.open() as stream:
        excluded = {r['sequence_id'] for r in csv.DictReader(stream)}
    if len(excluded) != 17 or len(mapping) != len(mapping_rows):
        raise ValueError('Expected 17 exclusions and a unique sequence map')
    groups = {}
    for r in mapping_rows:
        if groups.setdefault(r['event_id'], r['split']) != r['split']:
            raise ValueError('Event group crosses splits')
    seeds, skipped = load_seeds(args.seeds, mapping, excluded, args.allow_flagged_seeds)
    if not seeds:
        raise ValueError('No eligible reviewed train/validation seeds')
    jobs = seeds[args.shard_index::args.num_shards]
    if args.limit:
        jobs = jobs[:args.limit]
    plans = [(seed, frame_list(args.images_root, seed)) for seed in jobs]
    args.output.mkdir(parents=True, exist_ok=True)
    input_hashes = {str(p): digest(p) for p in [*args.seeds, args.split_map, args.excluded, args.human_manifest]}
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                if k not in ('seeds', 'shard_index', 'num_shards', 'limit', 'dry_run', 'work_dir')}
    plan = dict(total_eligible_sequences=len(seeds), shard_sequences=len(plans), skipped=skipped,
                sequences=[dict(sequence_id=s['sequence_id'], frames=len(f), earliest_offset_s=f[0][1]) for s, f in plans],
                input_sha256=input_hashes, settings=settings)
    write_json(args.output/f'plan_shard{args.shard_index}.json', plan)
    print(f'{len(seeds)} eligible sequences; {len(plans)} in this shard; {len(skipped)} skipped seed records')
    if args.dry_run or not plans:
        return
    import torch
    from PIL import Image
    from sam2.build_sam import build_sam2_video_predictor
    import sam2.sam2_video_predictor as video_module
    if not torch.cuda.is_available():
        raise RuntimeError('Run inference inside a Slurm GPU allocation')
    if args.checkpoint is None:
        from huggingface_hub import HfApi, hf_hub_download
        revision = HfApi().model_info(args.model_id, revision=args.revision).sha
        args.checkpoint = Path(hf_hub_download(args.model_id, 'sam2.1_hiera_large.pt', revision=revision))
    else:
        revision = 'local_checkpoint_see_sha256'
    config = dict(settings=settings, input_sha256=input_hashes, checkpoint_sha256=digest(args.checkpoint),
                  hf_revision=revision, sam2_predictor_sha256=digest(Path(video_module.__file__)),
                  torch_version=torch.__version__, confidence_threshold=0.5)
    predictor = build_sam2_video_predictor(args.model_config, str(args.checkpoint), device='cuda',
                                          hydra_overrides_extra=['++model.fill_hole_area=0'])
    # Some upstream builders append fill_hole_area=8 after user overrides.
    # Enforce this on the built predictor to avoid the optional CUDA extension.
    predictor.fill_hole_area = 0
    with args.human_manifest.open() as stream:
        human = {r['image_id'] for line in stream if line.strip()
                 for r in [json.loads(line)] if r.get('bbox_status') == 'annotated' and r.get('boxes')}
    for seed, frames in plans:
        run_sequence(seed, frames, predictor, args, config, human)


if __name__ == '__main__':
    main()
