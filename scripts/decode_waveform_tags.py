"""Run the frozen CP + ACB tag analysis from immutable Penn result tables."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time


def write_json(path, obj):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--deadline-utc', required=True, help='UTC YYYY-MM-DDTHH:MM:SS')
    args = parser.parse_args()
    deadline = datetime.strptime(args.deadline_utc, '%Y-%m-%dT%H:%M:%S').replace(tzinfo=timezone.utc)
    seconds = min(420, int(deadline.timestamp() - time.time()) - 30)
    if seconds < 60:
        raise RuntimeError('Insufficient time in approved window')
    signal.alarm(seconds)
    job = os.environ['EDEN_JOB_ID']
    output = Path(os.environ['EDEN_OUTPUT_DIR'])

    def check_budget():
        if shutil.disk_usage(output).free < 11 * 1024**3:
            raise RuntimeError('Insufficient disk headroom')
        if sum(p.stat().st_size for p in output.rglob('*') if p.is_file()) > 32 * 1024**2:
            raise RuntimeError('Output exceeded expected size')

    check_budget()
    folder = output / 'analysis'
    folder.mkdir()
    os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                      NUMEXPR_NUM_THREADS='1', MPLCONFIGDIR=str(output / 'mpl'),
                      XDG_CACHE_HOME=str(output / 'cache'), TMPDIR=str(output))
    from src.data.io import require_compute
    require_compute()
    from src.experiments.tuning.waveform_tag_cohort import load_cohort, STRATA, WAVE
    from src.experiments.tuning.waveform_tag_decoding import (
        compare, matched_scores, shuffle_control, MODEL, SEED, SHUFFLES, THRESHOLD,
    )

    data, audit = load_cohort(args.input_root)
    metrics, predictions, models, folds = compare(data)
    groups, by_mouse = matched_scores(data, predictions)
    means = metrics.groupby('model')[['auc', 'ba']].mean().to_dict('index')
    matched = by_mouse.groupby('model')[['auc', 'ba']].mean().to_dict('index')
    null, reference = shuffle_control(data, folds, means['waveform']['auc'], check_budget)
    counts = data.groupby(['animal'] + STRATA + ['alternate_source', 'label']).size()
    counts = counts.unstack(fill_value=0).reset_index()
    outputs = dict(cohort=data, strata=counts, predictions=predictions, metrics=metrics,
                   matched=groups, matched_mouse=by_mouse, shuffles=null)
    for name, frame in outputs.items():
        frame.to_csv(folder / f'{name}.csv', index=False, mode='x')
    check_budget()
    from src.experiments.tuning.waveform_tag_figures import draw
    font = draw(metrics, predictions, folder)
    config = dict(job=job, study='as-study-waveform-tag-decoding', python=sys.version,
                  packages={k: version(k) for k in ['scikit-learn', 'numpy', 'pandas', 'scipy',
                                                    'matplotlib', 'omegaconf']},
                  audit=audit, classifier=MODEL, penalty='l2', positive='D1', threshold=THRESHOLD,
                  primary=WAVE, scaler='StandardScaler on training fold only', font=font,
                  shuffles=SHUFFLES, seed=SEED, strata=STRATA, deadline_utc=args.deadline_utc)
    summary = dict(equal_mouse=means, equal_mouse_matched=matched, conditional_null=reference,
                   chance=dict(auc=.5, ba=.5))
    write_json(folder / 'resolved.json', config)
    write_json(folder / 'models.json', models)
    write_json(folder / 'summary.json', summary)
    print(json.dumps(summary), flush=True)
    check_budget()
    receipt = dict(inputs=audit['inputs'], outputs=[
        dict(versionId=f'as-wave-{job}', path='analysis', kind='analysis', seed=SEED)])
    try:
        from eden_compute.manifest import write_manifest
    except ModuleNotFoundError:
        # The workstation interpreter may only have the research environment.
        write_json(output / 'eden-artifacts.json', receipt)
    else:
        write_manifest(**receipt)
    write_json(output / 'eden-result.json', {'resolvedConfig': 'output/analysis/resolved.json'})


if __name__ == '__main__':
    main()
