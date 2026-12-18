"""G1-6-12. Train proposal localization on missed pre-NMS shortlist targets using the fixed 10r split."""

from models.graph_local.instance_proposals import SHORTLIST_LOCALIZATION_WEIGHT
from tools.owod.diagnostics.run_m_task1_within_class import run_screen


def main():
    run_screen('G1-6-12', 'shortlist_localization', SHORTLIST_LOCALIZATION_WEIGHT,
               ('loss_shortlist_localization', 'shortlist_localization_eligible_unscaled',
                'shortlist_localization_supported_unscaled'), 0, __doc__)


if __name__ == '__main__':
    main()
