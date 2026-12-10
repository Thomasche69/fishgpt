"""Checks for the training batches (fishgpt/train/loader.py)."""

import numpy as np
import pytest
import torch

from fishgpt.train.loader import ChatStream, PretrainStream, pack

EOS = 0


def write_shards(tmp_path, sizes):
    """Shards whose tokens are a running count, so every batch shows where it came from."""
    paths, start = [], 0
    for i, n in enumerate(sizes):
        path = tmp_path / f"shard{i}.bin"
        np.arange(start, start + n, dtype="<u2").tofile(path)
        paths.append(path)
        start += n
    return paths


def counting_fetch(paths):
    calls = []

    def fetch(i):
        calls.append(i)
        return paths[i]

    return fetch, calls


def test_pretrain_reads_the_shards_in_order_and_skips_short_tails(tmp_path):
    paths = write_shards(tmp_path, [20, 9, 16])  # batches of 8: 2, 1 and 2 fit
    fetch, calls = counting_fetch(paths)
    stream = PretrainStream([20, 9, 16], fetch, seq_len=4, rows=2)
    assert stream.tokens_per_epoch == 40
    firsts = []
    for _ in range(6):
        ids, mask = stream.next_batch()
        assert ids.shape == (2, 4) and ids.dtype == torch.int64 and mask is None
        assert torch.equal(ids.flatten(), torch.arange(ids[0, 0], ids[0, 0] + 8))  # contiguous
        firsts.append(int(ids[0, 0]))
    assert firsts == [0, 8, 20, 29, 37, 0]  # shard 0, shard 0, shard 1, shard 2, shard 2, epoch 2
    assert stream.state_dict()["epoch"] == 1
    assert calls == [0, 1, 2, 0]  # each shard opened only when it is needed


def test_pretrain_resumes_exactly_where_it_stopped(tmp_path):
    paths = write_shards(tmp_path, [20, 9, 16])
    stream = PretrainStream([20, 9, 16], lambda i: paths[i], seq_len=4, rows=2)
    for _ in range(3):
        stream.next_batch()
    saved = stream.state_dict()
    expected = [stream.next_batch()[0] for _ in range(4)]
    again = PretrainStream([20, 9, 16], lambda i: paths[i], seq_len=4, rows=2)
    again.load_state_dict(saved)
    for want in expected:
        assert torch.equal(again.next_batch()[0], want)


def test_pretrain_notices_a_shard_of_the_wrong_length(tmp_path):
    paths = write_shards(tmp_path, [20])
    stream = PretrainStream([24], lambda i: paths[i], seq_len=4, rows=2)
    with pytest.raises(ValueError, match="manifest"):
        stream.next_batch()


def test_pretrain_refuses_shards_too_small_for_one_batch(tmp_path):
    with pytest.raises(ValueError):
        PretrainStream([5, 7], lambda i: None, seq_len=4, rows=2)


def test_pack_puts_every_item_in_exactly_one_row_and_fills_rows_well():
    lengths = np.array([6, 4, 5, 5, 2, 8])
    rows = pack(lengths, capacity=10)
    assert sorted(i for row in rows for i in row) == list(range(6))
    assert all(lengths[row].sum() <= 10 for row in rows)
    assert len(rows) == 3  # 8+2, 6+4, 5+5: no room wasted


def test_pack_wastes_little_on_realistic_lengths():
    lengths = np.random.default_rng(0).lognormal(6.5, 0.8, 5000).astype(int).clip(1, 2048)
    rows = pack(lengths, capacity=2048)
    assert lengths.sum() / (len(rows) * 2048) > 0.97


def conversations(lengths, seed=0):
    """Conversation c is made of token c + 1 (so it can be recognised); its mask is random."""
    rng = np.random.default_rng(seed)
    tokens = np.concatenate([np.full(n, c + 1, dtype="<u2") for c, n in enumerate(lengths)])
    mask = (rng.random(len(tokens)) > 0.5).astype(np.uint8)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    return tokens, mask, offsets


def epoch_of_rows(stream, batches):
    rows = [stream.next_batch() for _ in range(batches)]
    return torch.cat([r[0] for r in rows]), torch.cat([r[1] for r in rows])


def test_chat_rows_hold_whole_conversations_with_their_masks_and_padding():
    lengths = [7, 3, 12, 5, 9, 2, 6, 4]  # the 12 is longer than a row: it keeps its first 10 tokens
    tokens, mask, offsets = conversations(lengths)
    stream = ChatStream(tokens, mask, offsets, seq_len=10, rows=2, pad_id=EOS)
    assert stream.truncated == 1
    batches = stream.tokens_per_epoch // (2 * 10)
    ids, m = epoch_of_rows(stream, batches)
    seen = {}
    for row, row_mask in zip(ids, m):
        for value in row.unique().tolist():
            if value != EOS:
                seen[value] = seen.get(value, 0) + int((row == value).sum())
                where = row == value
                c = value - 1
                start = offsets[c]
                n = int(where.sum())
                assert torch.equal(row_mask[where], torch.from_numpy(mask[start:start + n].astype(bool)))
        assert not row_mask[row == EOS].any()  # padding is never trained on
    for value, count in seen.items():
        assert count == min(lengths[value - 1], 10)  # each conversation at most once, and whole
    # Rows that don't fill a last batch (5 rows, batches of 2) wait for the next epoch's order.
    unseen = {c for c in range(len(lengths)) if c + 1 not in seen}
    waiting = [p for p in stream.packs if set(p) & unseen]
    assert all(set(p) <= unseen for p in waiting) and len(waiting) == len(stream.packs) % 2 == 1


def test_chat_epochs_shuffle_rows_deterministically():
    tokens, mask, offsets = conversations([3, 4, 5, 6, 7, 8, 2, 3, 9, 1, 4, 6])
    a = ChatStream(tokens, mask, offsets, seq_len=10, rows=2, seed=1)
    b = ChatStream(tokens, mask, offsets, seq_len=10, rows=2, seed=1)
    n = a.tokens_per_epoch // 20
    first_a, second_a = epoch_of_rows(a, n)[0], epoch_of_rows(a, n)[0]
    first_b = epoch_of_rows(b, n)[0]
    assert torch.equal(first_a, first_b)  # same seed, same order
    assert not torch.equal(first_a, second_a)  # a new order each epoch
    ordered = ChatStream(tokens, mask, offsets, seq_len=10, rows=2, shuffle=False)
    assert torch.equal(epoch_of_rows(ordered, n)[0], epoch_of_rows(ChatStream(
        tokens, mask, offsets, seq_len=10, rows=2, shuffle=False), n)[0])


def test_chat_resumes_exactly_where_it_stopped_even_across_epochs():
    tokens, mask, offsets = conversations([3, 4, 5, 6, 7, 8, 2, 3, 9, 1, 4, 6])
    stream = ChatStream(tokens, mask, offsets, seq_len=10, rows=2, seed=3)
    n = stream.tokens_per_epoch // 20
    for _ in range(n - 1):
        stream.next_batch()
    saved = stream.state_dict()
    expected = [stream.next_batch() for _ in range(3)]  # the last of epoch 1, then epoch 2
    again = ChatStream(tokens, mask, offsets, seq_len=10, rows=2, seed=3)
    again.load_state_dict(saved)
    for ids, m in expected:
        got_ids, got_m = again.next_batch()
        assert torch.equal(got_ids, ids) and torch.equal(got_m, m)
