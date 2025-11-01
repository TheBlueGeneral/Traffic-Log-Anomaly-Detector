from preprocess import normalize_line
def test_norm():
    s = 'INFO hdfs Client connected from 192.168.1.5 for hdfs'
    assert '<ip>' in normalize_line(s)
