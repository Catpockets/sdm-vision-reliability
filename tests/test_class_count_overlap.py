import json
from pathlib import Path
import sys
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from audit_class_count_overlap import CLASS_COUNTS, class_ids, exact_matches, selected_test_indices


class ClassCountOverlapTests(unittest.TestCase):
    def test_exact_match_retains_each_pair(self):
        development = np.array([[1, 2], [3, 4], [1, 2]], dtype=np.uint8)
        test = np.array([[3, 4], [1, 2], [1, 2], [1, 3]], dtype=np.uint8)
        self.assertEqual(exact_matches(development, test), [(0, 1), (0, 2), (1, 0), (2, 1), (2, 2)])

    def test_published_overlap_uses_both_selected_class_labels(self):
        path = ROOT / 'docs/assets/cifar100-convnext-class-count-overlap.json'
        evidence = json.loads(path.read_text())
        matches = evidence['development_test_matches']
        self.assertEqual(len(matches), 10)
        self.assertEqual(evidence['trials_examined'], 30)
        affected = {}
        for count in CLASS_COUNTS:
            for trial in range(1, 6):
                indices = selected_test_indices(matches, class_ids(trial, count))
                if indices:
                    affected[count, trial] = indices
        self.assertEqual(affected, {(25, 1): [1357], (25, 2): [1357], (25, 4): [2996, 5564]})
        self.assertEqual(affected, {(row['class_count'], row['trial']): row['test_indices_with_development_copy']
                                    for row in evidence['affected_trials']})
        implicated = {index for indices in affected.values() for index in indices}
        for match in matches:
            if match['test_index'] in implicated:
                self.assertNotEqual(match['development_class'], match['test_class'])
                self.assertEqual(match['development_role'], 'training_reference')
