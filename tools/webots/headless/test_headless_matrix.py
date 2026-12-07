import json
from pathlib import Path
from sys import path


path.insert(0, str(Path(__file__).parent))
import matrix


def test_pending_history_preserves_started_and_unsuccessful_episodes(tmp_path):
    frozen = {'seeds': [0, 1], 'modes': ['A', 'D'], 'routes': [{'route_id': 'corner'}]}
    for key in ('0/A', '0/D', '1/A'):
        (tmp_path / 'episodes' / 'corner' / key / 'attempt-0001').mkdir(parents=True)
    record = tmp_path / 'episodes/corner/0/A/attempt-0001/attempt.json'
    record.write_text(json.dumps({'status':'agent_failure'}))
    record = tmp_path / 'episodes/corner/1/A/attempt-0001/attempt.json'
    record.write_text(json.dumps({'status':'technical_failure'}))
    assert list(matrix.pending(frozen, tmp_path)) == [
        ('corner', 0, 'A', 'agent_failure'), ('corner', 0, 'D', 'incomplete'),
        ('corner', 1, 'A', 'technical_failure'), ('corner', 1, 'D', 'pending'),
    ]
