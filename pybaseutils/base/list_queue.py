# -*- coding: utf-8 -*-
"""
# --------------------------------------------------------
# @Author : Pan
# @E-mail : 
# @Date   : 2025-07-15 10:56:37
# @Brief  : 列表队列
# --------------------------------------------------------
"""
import math
import queue
import time
import numbers


class Queue():
    """普通队列，多个POD请求时，无法实现同步数据"""

    def __init__(self, name="defaultlist", maxsize=10, **kwargs):
        """
        queue是一个列表队列，队列大小由maxsize指定
        :param name: 队列名称
        :param maxsize:
        """
        self.name = name
        self.maxsize = maxsize
        assert self.maxsize > 0, "maxsize must be greater than 0"
        self.queue = queue.Queue(maxsize=maxsize)

    def empty(self, ):
        return self.queue.empty()

    def __del__(self):
        if not self.queue.empty(): self.queue.queue.clear()

    def get_queue(self, ):
        return self.queue.queue

    def set_queue(self, queue):
        self.queue = queue

    def qsize(self) -> int:
        return self.queue.qsize()

    def pop(self, block=True, timeout=None):
        """
        Remove and return an item from the queue,index=0
        :param block: 队列数据不足时，是否阻塞等待,True：阻塞等待队头数据; False：不等待,直接返回None
        :param timeout: 超时时间
        :return: 弹出的队列数据
        """
        try:
            out = self.queue.get(block=block, timeout=timeout)
        except:
            out = None
        return out

    def pop_items(self, nums=1, block=True, timeout=None):
        """
        弹出队列的多个项
        :param nums: 弹出队列的数量
        :param block: 队列数据不足时，是否阻塞等待,True：阻塞等待nums个数据; False：不等待,直接弹出队头数据，可能弹出不足nums个数据
        :param timeout: 超时时间
        :return: 弹出的队列数据
        """
        items = []
        for i in range(nums):
            item = self.pop(block=block, timeout=timeout)
            if item: items.append(item)
        return items

    def get(self, index=0):
        """get an item from the queue,index=0"""
        return self.queue.queue[index]

    def get_items(self, nums=1, index: list = []):
        """
        获取队列的多个项
        :param nums: 获取队列的数量
        :param index: 获取队列的索引
        :return: 获取的队列数据
        """
        if index:
            items = [self.queue.queue[i] for i in index]
        else:
            items = [self.queue.queue[i] for i in range(nums)]
        return items

    def put(self, item, block=False, timeout=None):
        """
        Put an item into the queue,index=n
        :param item: 要放入队列的项
        :param block: True当队列满了,阻塞等待插入数据; False,不等待,直接弹出队头数据再插入数据
        :param timeout: 超时时间,block=True且超过timeout仍无空间时抛出queue.Full
        :return:
        """
        while self.qsize() >= self.maxsize and not block: self.pop()
        return self.queue.put(item, block=block, timeout=timeout)

    def get_window(self, wsize=1, step=1, block=True, timeout=None):
        """
        获取队列的窗口数据
        :param wsize: 窗口大小
        :param step: 窗口滑动步长
        :param block: 当队列数据不足时，是否阻塞等待,True：阻塞等待窗口数据; False：不等待,直接返回空列表
        :param timeout: 超时时间
        :return: 队列窗口数据
        """
        t1 = time.time()
        while self.qsize() < wsize and block:  # 等待队列数据足够
            time.sleep(0.05)
            if isinstance(timeout, numbers.Number) and (time.time() - t1) > timeout: break
        if self.qsize() >= wsize:
            data1 = self.pop_items(nums=step, block=block, timeout=timeout)
            data2 = self.get_items(nums=wsize - step)
            datas = data1 + data2
            if len(datas) > wsize: datas = datas[:wsize]
            return datas
        return []

    def clear(self):
        """清空队列"""
        while not self.queue.empty():
            self.queue.get_nowait()


def producer_demo(block=True):
    import PIL.Image as Image
    from pybaseutils import base64_utils
    # q.clear()
    for i in range(100):
        data = Image.open('/home/PKing/Pictures/test.jpg')
        item = {"file": f"{i:02d}.jpg", 'data': data}
        print(f"producer{i:02d} | q={q.qsize():2d} | item={item}")
        item = base64_utils.serialization(item)
        q.put(item, block=block)
    info = q.get_queue()
    item = base64_utils.deserialization(item, img_type="pil")
    print(item)


def consumer_demo(block=True):
    import cv2
    from pybaseutils import base64_utils
    for i in range(10000):
        time.sleep(0.5)
        item = q.get_window(wsize=5, step=1, block=block)
        item = base64_utils.deserialization(item, img_type="pil")
        print(f"consumer{i:02d} | q={q.qsize():2d} | item={item}")
    # q.close()


if __name__ == '__main__':
    q = Queue(maxsize=10)
    producer_demo()
    # consumer_demo()
