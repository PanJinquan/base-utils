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


def curve_score(s, m=0.3):
    """
    曲线拉伸相似度分数:s'=s^m(幂函数)
    当0<m<1时,中间分数整体上移(开方效果),端点0和1保持不变;
    m=0.3时,0.5->0.80
    :param s: 相似度,范围[0,1],支持标量或数组
    :param m: 幂指数,越小拉伸越强;m<1上移,m>1下移
    :return: 拉伸后的分数
    """
    return np.power(s, m)


if __name__ == '__main__':
    m = [0.2, 0.3, 0.4, 0.5]
    x = np.arange(0, 1.0, 0.01)
    y = [curve_score(x, m=a) for a in m]
    plot_utils.plot_lines([x] * (len(m) + 1), [x] + y, names=[1] + m)
