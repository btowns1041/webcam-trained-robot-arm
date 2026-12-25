from results.batch_speed import winning_sizes


def test_winning_sizes_lists_only_the_faster_ones():
    assert winning_sizes([1, 2, 4, 8], [4, 9, 5, 3], [5, 5, 5, 5]) == [1, 8]


def test_no_wins_gives_an_empty_list():
    assert winning_sizes([1, 2], [6, 9], [5, 5]) == []
