# -*-coding: utf-8 -*-
"""
    @Author : PKing
    @E-mail :
    @Date   : 2023-09-12 15:52:11
    @Brief  : https://blog.csdn.net/qq233325332/article/details/131326274
              https://blog.csdn.net/weixin_40582034/article/details/129158645
"""

import sys
import os
import threading
import logging
import json
import queue
import time
import redis
from redis import StrictRedis

url = "redis://@10.11.18.202:6379"


class RedisQueue():
    """Redis队列,多个POD请求时，通过Redis实现同步数据"""

    def __init__(self, name="defaultlist", maxsize=10, **kwargs):
        """
        queue是一个列表队列，队列大小由maxsize指定
        :param name: 队列名称
        :param maxsize:
        """
        self.name = name
        self.maxsize = maxsize
        self.pool = redis.ConnectionPool().from_url(url=url)
        self.client = StrictRedis(connection_pool=self.pool)


if __name__ == '__main__':
    q = RedisQueue(maxsize=5)
    for i in range(10):
        q.put({"file": f"{i:04d}.jpg"})
    print(q.get_queue())
    for i in range(3):
        print(q.get_window(wsize=2, step=1))
    print(q.get_queue())
