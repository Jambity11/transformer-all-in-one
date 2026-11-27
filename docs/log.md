# 记录完成进度

## 11/5

- 搞那个矩阵的 transpose 到底是怎么一回事，size，步长
- 整理一下目前写的

## 10/28

实现多头注意力的类，没实现完

## 10/27

将文件结构改成：
- 基础函数写在 `functional.py`
  - 缩放点积注意力
  - mask
  - key_padding_mask
- 模块写在 `modules/xxx`
  - `attention.py`
    - 多头注意力类

