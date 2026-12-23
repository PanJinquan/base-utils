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
pool = redis.ConnectionPool().from_url(url=url)
client = StrictRedis(connection_pool=pool)
