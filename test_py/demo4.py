# -*- coding: utf-8 -*-
"""
# --------------------------------------------------------
# @Author : Pan
# @E-mail :
# @Date   : 2025-07-08 14:10:15
# @Brief  : 转换labelme标注数据为voc格式
# --------------------------------------------------------
"""

import cv2
from pybaseutils import image_utils, plot_utils
import numpy as np


def get_step_index(c, s):
    """生成一个以c为中心，长度为s的列表"""
    # start = c - (s - 1) // 2  # 偏右
    start = c - s // 2  # 偏左
    return list(range(max(start, 0), start + s))


if __name__ == '__main__':
    s = 2
    c = 0
    y = get_step_index(c, s)
    print(y)
