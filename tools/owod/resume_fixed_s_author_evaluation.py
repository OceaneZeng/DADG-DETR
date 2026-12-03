"""Resume the fixed S Task 1 run without an author evaluation before training."""

import argparse
from pathlib import Path

import main as training


def main():
    parser = argparse.ArgumentParser(parents=[training.get_args_parser()])
    args = parser.parse_args()
    if (not args.resume or args.eval or args.skip_eval or args.owod_stage != 0
            or args.owod_phase != 'increment' or args.pause_after_epochs != 7 or args.eval_interval != 7):
        parser.error('Expected the fixed S Task 1 round-seven recovery plan')
    if Path(args.resume).name != 'checkpoint0004.pth':
        parser.error('Expected the archived fifth-round checkpoint')

    train_one_epoch = training.train_one_epoch
    evaluate = training.evaluate
    resumed_training = False

    def train_after_restore(*positional, **keyword):
        nonlocal resumed_training
        if not resumed_training and args.start_epoch != 5:
            raise ValueError('Expected to resume training at the start of the sixth round')
        resumed_training = True
        return train_one_epoch(*positional, **keyword)

    def evaluate_after_training(*positional, **keyword):
        if not resumed_training:
            if args.start_epoch != 5:
                raise ValueError('Unexpected epoch for the startup evaluation')
            print('Skipping the startup evaluation of the fifth-round checkpoint.', flush=True)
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
