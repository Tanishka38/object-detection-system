from collections import Counter


def count_objects(result):
    names = [result.names[int(c)] for c in result.boxes.cls]
    return Counter(names)