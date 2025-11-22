import os


train = '/home/share/huadjyin/home/nemanjaudovic/datasets/Homo_sapiens/Tiberius/chunks_50004_0/train.txt'
val = '/home/share/huadjyin/home/nemanjaudovic/datasets/Homo_sapiens/Tiberius/chunks_50004_0/val.txt'
test = '/home/share/huadjyin/home/nemanjaudovic/datasets/Homo_sapiens/Tiberius/chunks_50004_0/test.txt'
with open(train, 'r') as f:
    lines = f.readlines()
    print(len(lines))

with open(val, 'r') as f:
    lines = f.readlines()
    print(len(lines))

with open(test, 'r') as f:
    lines = f.readlines()
    print(len(lines))