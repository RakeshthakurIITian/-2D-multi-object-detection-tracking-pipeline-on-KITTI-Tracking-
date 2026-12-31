import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate_detection import evaluate_class_ap
from kitti_io import KittiLabel
from robustness import analyze_sequence_class
from track import linear_assign


class MatchingTests(unittest.TestCase):
    def test_constrained_assignment(self):
        pairs, rows, cols = linear_assign(np.array([[0., .4], [.4, .51]]), .5)
        self.assertEqual(set(pairs), {(0, 1), (1, 0)})
        self.assertEqual((rows, cols), ([], []))

    def test_rectangular_empty_and_invalid_costs(self):
        self.assertEqual(linear_assign(np.empty((0, 2)), .5), ([], [], [0, 1]))
        self.assertEqual(linear_assign(np.array([[np.nan, .6]]), .5), ([], [0], [0, 1]))
        pairs, rows, cols = linear_assign(np.array([[.4, .1, .5], [.1, .4, .5]]), .5)
        self.assertEqual((pairs, rows, cols), ([(0, 1), (1, 0)], [], [2]))

    def test_ap_crowded(self):
        a = np.array([0., 0., 10., 10.])
        key = ('drive', 0)
        gt = {key: np.array([a, a + [2, 0, 2, 0]])}
        preds = [('drive', 0, .9, a), ('drive', 0, .8, a + [.5, 0, .5, 0])]
        self.assertEqual(evaluate_class_ap(gt, {}, preds, .5)[0], 1.)

    def test_ap_duplicate_ignore_and_empty(self):
        box = np.array([0., 0., 10., 10.])
        gt = {('d', 0): np.array([box])}
        ignore = {('d', 1): np.array([box])}
        preds = [('d', 0, .9, box), ('d', 0, .8, box), ('d', 1, .7, box)]
        ap, recall, precision, scores = evaluate_class_ap(gt, ignore, preds, .5)
        self.assertEqual((ap, recall[-1], precision[-1], len(scores)), (1., 1., .5, 2))
        self.assertEqual(evaluate_class_ap(gt, {}, [], .5)[0], 0.)
        self.assertIsNone(evaluate_class_ap({}, {}, preds, .5)[0])

    @staticmethod
    def label(frame, identity, occlusion=0, x=0):
        return KittiLabel(frame, identity, 'Car', 0., occlusion, 0., x, 0., x+10., 10.)

    def test_one_detection_cannot_cover_two_objects(self):
        gt = [self.label(0, 1), self.label(0, 2, x=2)]
        result = analyze_sequence_class(gt, [self.label(0, 7)], 'Car')
        self.assertEqual(result['occlusion_recall']['0']['recall'], .5)

    def test_occlusion_and_missing_scale_endpoints(self):
        gt = [self.label(i, 1, state) for i, state in enumerate([0, 1, 2, 0])]
        for end_id, expected in [(7, 1), (9, 0), (None, 0)]:
            preds = [self.label(0, 7), self.label(2, 9)]
            if end_id is not None:
                preds.append(self.label(3, end_id))
            result = analyze_sequence_class(gt, preds, 'Car')
            event = result['occlusion_reappearance']
            self.assertEqual((event['events'], event['recovered']), (1, expected))
            self.assertEqual(result['scale_shift_id_continuity']['stable']['pairs'], 3)

    def test_censored_unknown_and_gap(self):
        for states in [[(0,0),(1,1)], [(0,0),(1,1),(2,3),(3,0)], [(0,0),(1,1),(3,0)]]:
            gt = [self.label(i,1,state) for i,state in states]
            self.assertEqual(analyze_sequence_class(gt, [], 'Car')['occlusion_reappearance']['events'],0)


if __name__ == '__main__':
    unittest.main()
