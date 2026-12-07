"""
# --------------------------------------------------------
# @Author : Pan
# @E-mail : 
# @Date   : 2026-11-20 14:43:07
# @Brief  :
# --------------------------------------------------------
"""
import os
import traceback
import copy
import uuid
from tqdm import tqdm
from pybaseutils import file_utils, json_utils
from pybaseutils.cvutils import video_utils


def check_question(question):
    if question['type'] == "noul":
        target = question["target"]
        assert abs(1 - sum(target.values())) < 0.01, f"type is noul,sum target is 1.0,question={question}"
    return question


def check_media(media):
    return media


def get_media_type(anno):
    if anno['file_type'] in ["video", "video_segment"]:
        return "video"
    elif anno['file_type'] in ["image"]:
        return "image"
    else:
        raise ValueError("unknown media type={}".format(anno['file_type']))


def get_video_fps(path: str, fps=-1):
    """
    获取视频的fps
    :param path: 视频路径
    :param fps: 视频fps
    :return: fps
    """
    assert os.path.exists(path), f"path not exists={path}"
    if fps > 0: return fps
    width, height, num_frames, vfps = video_utils.get_video_info(path, disp=False)
    t = num_frames / vfps
    if t < 1.0:
        fps = 4
    elif t < 2.0:
        fps = 3
    elif t < 3.0:
        fps = 2
    else:
        fps = 1
    return fps


def get_jev_data(file, dir, fps=3, phase="train"):
    outs = []
    try:
        anno = json_utils.load_json(file)
        w, h, name = anno['image_width'], anno['image_height'], anno['file_name']
        media_type = get_media_type(anno)
        data = anno["jev"]
        question = data.pop("question")
        idxs = f"{uuid.uuid4().hex}"
        path = file_utils.get_file_name(os.path.dirname(file), dir)
        path = os.path.join(path, name)
        fps = get_video_fps(os.path.join(dir, path), fps=fps)
        if media_type == "video":
            data['state']['video'] = "<video:1>"
            media = [{"type": "video", "path": path, "fps": fps}]
        elif media_type == "image":
            data['state']['image'] = "<image:1>"
            media = [{"type": "image", "path": path, "w": w, "h": h}]
        else:
            raise ValueError("unknown media type={}".format(anno['file_type']))
        data['media'] = media
        data["split"] = phase
        for i, ques in enumerate(question):
            r = check_question(ques)
            item = copy.deepcopy(data)
            item['id'] = f"{idxs}_{i:04d}"
            target = ques.pop("target")
            item.update({"question": ques, "target": target})
            outs.append(item)
    except:
        print(file)
        traceback.print_exc()
    return outs


def json2jsonl(data_root, output="", fps=-1, phase="train"):
    """
    实现将json数据转换为jsonl
    :param data_root:
    :param output:
    :param fps: 视频fps,默认-1,根据视频时长自动计算
    :return:
    """
    dir, name = os.path.split(data_root)
    if not output: output = os.path.join(dir, f"{name}.jsonl")
    files = file_utils.get_files_list(data_root, postfix=["*.json"])
    datas = []
    for file in tqdm(files):
        outs = get_jev_data(file, dir=dir, fps=fps, phase=phase)
        if outs: datas.extend(outs)
    file_utils.json2jsonl(datas, output)
    return datas


if __name__ == "__main__":
    data_root = "/home/PKing/edudata/dataset/AICQ/dataset/aicq-jev/train"
    json2jsonl(data_root)
