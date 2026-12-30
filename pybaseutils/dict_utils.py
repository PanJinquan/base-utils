# -*- coding: utf-8 -*-
"""
# --------------------------------------------------------
# @Author : Pan
# @E-mail : 
# @Date   : 2025-08-20 16:04:27
# @Brief  :
# --------------------------------------------------------
"""
import json
import numpy as np
from typing import List, Tuple, Dict
from collections import defaultdict
from pybaseutils import image_utils, file_utils


class Objects(object):
    def __init__(self, boxes, label, score, names=[], size=[],
                 segms=[], masks=None, keypt=[], value=[],
                 traid=[], trace: defaultdict = None, color=[], image=None, file="",
                 keys=["names", "boxes", "score", "segms", "dists", "label"]
                 ):
        self.boxes = boxes  # 目标框(xmin,ymin,xmax,ymax)
        self.score = score  # 目标框置信度
        self.label = label  # 目标框类别
        self.keypt = keypt  # 目标关键点
        self.names = names  # 类别名称
        self.image = image  # 原始图像
        self.masks = masks  # 目标轮廓掩码
        self.segms = segms  # 目标轮廓[np.shape(n,2)]
        self.traid = traid  # 轨迹ID
        self.trace = trace  # 轨迹的历史数据
        self.value = value  # 一些数值
        self.depth = None  # 深度图
        self.dists = []  # 深度值(segms/boxes区域)
        self.color = [(255, 0, 0)] * len(boxes)  # 目标框颜色
        self.metas = defaultdict()  # 其他信息
        self.size = size  # 原始图像大小(w,h)
        self.file = file  # 文件路径
        self.keys = keys

    def update(self, **kwargs):
        """更新属性值"""
        for k, v in kwargs.items():
            setattr(self, k, v) if hasattr(self, k) else None

    def todict(self, keys: List = []):
        """将属性转为字典"""
        out = self.__dict__
        if keys: out = {k: out.get(k, None) for k in keys}
        return out

    def __str__(self):
        msgs = ""
        for k, v in self.todict(keys=self.keys).items():
            msgs += "{}:{}\n".format(k, v)
        return msgs

    @staticmethod
    def _empty(v):
        """判断v是否为空数据,支持多种类型"""
        if v is None: return True
        if isinstance(v, np.ndarray): return v.size == 0
        if isinstance(v, (list, tuple, str, dict, set)): return len(v) == 0
        return False

    def __len__(self):
        """返回目标数量"""
        return len(self.boxes) if self.boxes is not None and len(self.boxes) > 0 else len(self.names or [])

    def __getitem__(self, index):
        """
        支持类似list的索引和切片操作,如obj[0], obj[-1], obj[2:], obj[1:3]
        :param index: int索引/slice切片/索引列表
        :return: 新的Objects对象
        """
        if isinstance(index, slice):
            index = list(range(len(self)))[index]
        elif isinstance(index, (int, np.integer)):
            index = [int(index)]
        elif isinstance(index, np.ndarray):
            index = index.tolist()
        elif isinstance(index, tuple):
            index = list(index)
        return self.indices(index)

    def indices(self, index: List, keys=None):
        if keys is None: keys = self.keys
        keys = set(keys)
        obj = Objects(boxes=[], label=[], names=[], score=[], segms=[])
        # if len(index) == 0: return obj # 提前返回导致共享上下文丢失
        for k, v in self.__dict__.items():
            if k in keys:
                if self._empty(v):  # 修复空字段共享引用问题
                    v = v.copy() if isinstance(v, (np.ndarray, list, dict, set)) else v
                elif isinstance(v, np.ndarray):
                    v = v[index]
                else:
                    v = [v[i] for i in index]
            setattr(obj, k, v)
        return obj

    def get_obj(self, names: List, keys=None):
        """
        选择目标,返回新的Objects对象
        :param names: 需要筛选的类别名称
        :param keys: 需要返回哪些字段
        """
        if keys is None: keys = self.keys
        names = set(names)
        index = [i for i, n in enumerate(self.names) if n in names]
        obj = self.indices(index, keys)
        return obj

    def del_obj(self, names: List, keys=None):
        """
        删除目标,返回新的Objects对象
        :param names: 需要筛选的类别名称
        :param keys: 需要返回哪些字段
        """
        if keys is None: keys = self.keys
        names = set(names)
        index = [i for i, n in enumerate(self.names) if n not in names]
        obj = self.indices(index, keys)
        return obj

    def add_obj(self, obj: "Objects", keys=["names", "boxes", "score", "segms", "dists", "label"]) -> "Objects":
        """
        :param obj
        :return:
        """
        concat(self, obj, keys=keys)
        return self

    def draw(self, title="image", image=None, r=2, s=0.8, vis=True, delay=0):
        image = self.image if image is None else image
        if len(self.segms) > 0:
            image = image_utils.draw_image_contours(image, self.segms, alpha=0.2, thickness=r)
        if len(self.boxes) > 0:
            image = image_utils.draw_image_boxes_texts(image, self.boxes, self.names, thickness=r, fontScale=s,
                                                       drawType="chinese")
        if vis: image_utils.cv_show_image(title, image, delay=delay)
        return image


def concat(obj1: Objects, obj2: Objects, keys=["names", "boxes", "score", "segms", "dists", "label"]):
    """
    根据keys合并obj1和obj2的数据，非keys的属性，默认取obj1，obj1为空则取obj2
    :param obj1
    :param obj2
    :return: 返回合并后的obj1（就地修改）
    """
    keys = set(keys)
    for k, v in obj1.__dict__.items():
        v2 = getattr(obj2, k, None)
        if k in keys and isinstance(v, list) and isinstance(v2, list):
            v3 = v + v2
        elif k in keys and isinstance(v, np.ndarray) and isinstance(v2, np.ndarray):
            v3 = np.concatenate((v, v2), axis=0)
        else:
            v3 = v2 if Objects._empty(v) else v  # 默认取obj1，obj1为空则取obj2
        setattr(obj1, k, v3)
    return obj1


class Dict2Obj(object):
    """ dict转类对象"""

    def __init__(self, args):
        self.__dict__.update(args)


def str2dict(data: str):
    try:
        return json.loads(data)
    except Exception as e:
        print(e)
    return None


def dict_slice(data: Dict, slice=[]):
    """
    字典像列表一样切片
    :param data:
    :param slice:范围，如(2,3]表示选择第2到第3项(不含)(索引从0开始)
    :return:
    """
    out = dict(list(data.items())[slice[0]:slice[1]])
    return out


def dict_sort(data: Dict, reverse=False, use_key=True):
    """
    按照字典的key/value值排序
    :param data:
    :param reverse: False 升序,True  降序
    :param use_key: True使用key进行排序，False使用value进行排序
    """
    if use_key:
        dst = dict(sorted(data.items(), key=lambda x: x[0], reverse=reverse))
    else:
        dst = dict(sorted(data.items(), key=lambda x: x[1], reverse=reverse))
    return dst


def dict_concat(items: List, keys):
    """
    以第一个字典为基准，把多个字典（items 列表）合并成一个字典
    :param items: 待合并的字典列表
    :param keys: 对keys参数指定的键，把后续每个字典里对应的 list 或 ndarray 值依次拼接/连接；
    :return:
    """
    if not items: return {}
    news = items[0].copy()
    if len(items) == 1: return news
    for obj2 in items[1:]:
        for key, v1 in news.items():
            v2 = obj2.get(key, [])
            if key in keys and isinstance(v1, list):
                v2 = v2.tolist() if isinstance(v2, np.ndarray) else list(v2 or [])
                v = v1 + v2
            elif key in keys and isinstance(v1, np.ndarray):
                v2 = v2 if isinstance(v2, np.ndarray) else np.asarray(v2 if v2 is not None else [])
                if v1.size and v2.size:
                    v = np.concatenate((v1, v2), axis=0)
                else:
                    v = v2 if v1.size == 0 else v1
            else:
                v = v1  # 默认取v1
            news[key] = v
    return news


if __name__ == "__main__":
    image = np.zeros((500, 500, 3), dtype=np.uint8) + 128
    boxes = np.array([[100, 100, 200, 200], [300, 300, 400, 400]])
    score = np.array([0.9, 0.8])
    label = np.array([0, 1])
    names = ["cat", "dog"]
    obj1 = Objects(boxes=boxes, label=label, score=score, names=names, segms=[], image=image)
    obj2 = obj1.get_obj(["dog", "cat"])
    # obj2.draw("image")
    print(obj1)
    print(obj2[[0, 1]])
    # print(obj2[-1])
