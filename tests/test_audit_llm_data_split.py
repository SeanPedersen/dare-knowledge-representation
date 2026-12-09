"""Check exact-match verification and merged overlap boundaries."""
import importlib.util
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location('audit_llm_data_split', Path(__file__).parents[1] / 'experiments' / 'audit_llm_data_split.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_exact_overlap_spans_and_no_false_matches():
    train = np.array([1, 2, 3, 4, 5, 6, 9], dtype=np.int32)
    val = np.array([8, 2, 3, 4, 5, 6, 0], dtype=np.int32)
    result = module.audit(train, val, 3)
    assert result['matching_validation_windows'] == 3
    assert result['matching_validation_spans_half_open'] == [[1, 6]]
    assert result['matching_validation_token_count'] == 5
    assert module.audit(train, np.array([10, 11, 12], dtype=np.int32), 3)['matching_validation_windows'] == 0
