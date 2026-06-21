import sys
import torch
from data_preprocess import Data_processor
from amme.moe import MultiModalAttrRouteExperts_age
import requests


class Amme():
    def __init__(self, face_moe, vocal_moe, model_path):
        self.data_processor = Data_processor()
        model = MultiModalAttrRouteExperts_age(face_moe, vocal_moe)
        model.load_state_dict(torch.load(model_path)["state_dict"])
        model.eval()
        self.model = model.cuda()

    def predict(self, video_path, age):
        input = self.data_processor.video2input(video_path, age)
        output = self.model(input, input["face_attr_sim"], input["vocal_attr_sim"])
        for key in output:
            if not output[key] is None:
                output[key] = round(output[key].cpu().item()*10, 1)
        output["face_topk_phen"] = input["face_topk_attr"]
        output["vocal_topk_phen"] = input["vocal_topk_attr"]
        return output

if __name__ == "__main__":
    # 模型初始化参数Amme(人脸专家数， 声音专家数， 模型路径)
    # predict输入参数(视频路径， [年龄])
    # predict输出dict{'face':分数, 'vocal':分数, 'fusion':分数, 'face_topk_phen':人脸属性, 'vocal_topk_phen':声音属性}
    model = Amme(2,7,"your_save_path/checkpoint.pth.tar")
    video_path = "your_save_path/video.mp4"
    age = ["0"]
    output = model.predict(video_path, age)
    print(output)
    
    
    llm_url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"
    llm_headers = {
        "Authorization": "your_authorization_token",
        "Content-Type": "application/json"
    }
    with open("./ai_pain_assessment_prompt_en.md", "r", encoding="utf-8") as f:
        prompt_en = f.read()
    llm_data = {
        "model": "qwen-plus",
        "input": {"messages": [{"role": "system", "content": prompt_en}, {"role": "user", "content": str(output)}]},
        "result_format": "message",
        "parameters": {
            "temperature": 0.3,
            "max_tokens": 2048,
            "top_p": 0.9,
            "top_k": 50,
            "repetition_penalty": 1.1
        },
        "chat_template_kwargs": {
            "enable_thinking": True  # 医疗评估需要思考模式
        },
    }
    llm_response = requests.post(llm_url, headers=llm_headers, json=llm_data, timeout=60)
    llm_response.raise_for_status()
    llm_result = llm_response.json()
    print("llm_result")
    