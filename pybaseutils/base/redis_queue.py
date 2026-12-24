# -*-coding: utf-8 -*-
"""
    @Author : PKing
    @E-mail :
    @Date   : 2023-09-12 15:52:11
    @Brief  : https://blog.csdn.net/qq233325332/article/details/131326274
              https://blog.csdn.net/weixin_40582034/article/details/129158645
"""

import json
import queue
import time
import numbers
from redis import StrictRedis
from pybaseutils import time_utils

url = "redis://@10.11.18.202:6379"


class RedisQueue():
    """Redis队列,多个POD请求时，通过Redis实现同步数据"""

    def __init__(self, name="defaultlist", maxsize=10, url=url, **kwargs):
        """
        queue是一个列表队列，队列大小由maxsize指定
        :param name: 队列名称
        :param maxsize: 队列大小
        :param url: Redis连接地址
        :param kwargs: 其他Redis连接参数
        """
        self.name = name
        self.maxsize = maxsize
        self.client = StrictRedis.from_url(url=url, decode_responses=True, **kwargs)

    def _encode(self, item):
        """序列化数据,支持dict/list/str/int等类型"""
        return json.dumps(item, ensure_ascii=False)

    def _decode(self, item):
        """反序列化数据"""
        if item is None:
            return None
        try:
            return json.loads(item)
        except (TypeError, ValueError):
            return item

    def empty(self, ):
        return self.qsize() == 0

    def close(self):
        """
        释放Redis连接。
        必须在解释器退出前主动关闭: redis客户端的__del__在模块全局变量被清空后执行,
        其connection_pool.disconnect()->_checkpid()会因os.getpid为None而报错。
        """
        client = getattr(self, "client", None)
        if client is None:
            return
        self.client = None
        try:
            client.close()
        except Exception:
            pass
        del client  # 立即触发client.__del__,避免退出阶段执行

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __del__(self):
        # Redis队列数据在多个POD间共享,析构时不应删除队列数据,仅释放连接
        self.close()

    def get_queue(self, ):
        """获取队列所有数据"""
        return [self._decode(item) for item in self.client.lrange(self.name, 0, -1)]

    def set_queue(self, queue):
        """设置队列数据"""
        self.clear()
        if queue:
            self.client.rpush(self.name, *[self._encode(item) for item in queue])

    def qsize(self) -> int:
        return self.client.llen(self.name)

    def pop(self, block=True, timeout=None):
        """
        Remove and return an item from the queue,index=0
        :param block: 队列数据不足时，是否阻塞等待,True：阻塞等待队头数据; False：不等待,直接返回None
        :param timeout: 超时时间
        :return: 弹出的队列数据
        """
        try:
            if block:
                timeout = 0 if timeout is None else timeout
                out = self.client.blpop(self.name, timeout=timeout)
                out = out[1] if out else None
            else:
                out = self.client.lpop(self.name)
            return self._decode(out)
        except:
            return None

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
        item = self._decode(self.client.lindex(self.name, index))
        if item is None: raise IndexError("deque index out of range")
        return item

    def get_items(self, nums=1, index=None):
        """
        获取队列的多个项
        :param nums: 获取队列的数量
        :param index: 获取队列的索引
        :return: 获取的队列数据
        """
        if index:
            items = [self.get(i) for i in index]
        else:
            items = [self.get(i) for i in range(nums)]
        return items

    @time_utils.performance()
    def put(self, item, block=False, timeout=None):
        """
        Put an item into the queue,index=n
        :param item: 要放入队列的项
        :param block: True当队列满了,阻塞等待插入数据; False,不等待,直接弹出队头数据再插入数据
        :param timeout: 超时时间,block=True且超过timeout仍无空间时抛出queue.Full
        :return:
        """
        t1 = time.time()
        while self.qsize() >= self.maxsize:
            if not block:
                self.pop()
            else:
                time.sleep(0.05)
                if isinstance(timeout, numbers.Number) and (time.time() - t1) > timeout:
                    raise queue.Full
        return self.client.rpush(self.name, self._encode(item))

    @time_utils.performance()
    def get_window(self, wsize=1, step=1, block=True, timeout=None):
        """
        获取队列的窗口数据
        :param wsize: 窗口大小
        :param step 窗口滑动步长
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
        self.client.delete(self.name)


if __name__ == '__main__':
    import cv2
    from pybaseutils import base64_utils

    q = RedisQueue(maxsize=12)
    q.clear()
    for i in range(20):
        img = cv2.imread('/home/PKing/Pictures/test.jpg')
        img = base64_utils.serialization(img)
        item = {"file": f"{i:04d}.jpg", 'img': img}
        # item = {"file": f"{i:04d}.jpg"}
        print(f"q={q.qsize()}")
        q.put(item, block=False)
    data = q.get_queue()
    # print(data)
    for i in range(3):
        data = q.get_window(wsize=20, step=1,block=False)
        data = base64_utils.deserialization(data)
    data = q.get_queue()
    # print(que.get_queue())
    q.close()
