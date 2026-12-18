"""Resume the fixed S Task 1 run without an author evaluation before training."""

import argparse
from pathlib import Path

import main as training


def main():
    parser = argparse.ArgumentParser(parents=[training.get_args_parser()])
    parser.add_argument('--recovery-start-epoch', type=int)
    args = parser.parse_args()
    if (not args.resume or args.eval or args.skip_eval or args.owod_stage != 0
            or args.owod_phase != 'increment'):
        parser.error('Expected a fixed S Task 1 training recovery')
    checkpoint = Path(args.resume)
    start = args.recovery_start_epoch
    del args.recovery_start_epoch
    if (args.pause_after_epochs, args.eval_interval, checkpoint.name) == (7, 7, 'checkpoint0004.pth'):
        if start not in (None, 5):
            parser.error('The fifth-round checkpoint resumes at epoch index 5')
        start = 5
    elif (
        (args.pause_after_epochs, args.eval_interval, args.epochs, args.lr_drop, checkpoint.name)
        != (0, 50, 50, 50, 'checkpoint.pth') or start is None or not 1 <= start < 50
    ):
        parser.error('Expected the full S Task 1 plan and a verified pre-terminal checkpoint epoch')

    train_one_epoch = training.train_one_epoch
    evaluate = training.evaluate
    resumed_training = False

    def check_recovery():
        if args.owod_protocol != 's-owodb' or args.start_epoch != start:
            raise ValueError(f'Expected S-OWODB recovery at epoch index {start}')

    def train_after_restore(*positional, **keyword):
        nonlocal resumed_training
        if not resumed_training:
            check_recovery()
        resumed_training = True
        return train_one_epoch(*positional, **keyword)

    def evaluate_after_training(*positional, **keyword):
        if not resumed_training:
            check_recovery()
            print(f'Skipping startup evaluation of checkpoint epoch index {start - 1}.', flush=True)
            return None, None
        return evaluate(*positional, **keyword)

    training.train_one_epoch = train_after_restore
    training.evaluate = evaluate_after_training
    try:
        training.main(args)
    finally:
        training.train_one_epoch = train_one_epoch
        training.evaluate = evaluate


if __name__ == '__main__':
    main()
