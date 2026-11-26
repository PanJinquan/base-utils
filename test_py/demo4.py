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
from pybaseutils import image_utils

image_file = "/home/PKing/Pictures/dataset/红色.png"
image = image_utils.read_image(image_file, use_rgb=True)
image_utils.show_image("image", image)
cv2.imwrite("image.png", image)
