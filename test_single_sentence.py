# coding: UTF-8
import torch
import os
from models.bert import Config, Model  # 导入训练时的Config和Model类（确保路径正确）
from pytorch_pretrained import BertTokenizer  # 与训练时一致的Tokenizer
import torch.nn.functional as F


def load_trained_model(config, ckpt_path):
    """
    加载训练好的模型权重（增加路径检查）
    :param config: 模型配置类实例
    :param ckpt_path: 训练好的权重文件路径（bert.ckpt）
    :return: 加载权重后的模型
    """
    # 先检查权重文件是否存在
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"权重文件不存在！路径：{ckpt_path}\n请确认训练生成的bert.ckpt位置是否正确")
    
    # 1. 初始化模型结构（与训练时完全一致）
    model = Model(config).to(config.device)
    # 2. 加载训练好的权重（map_location自动匹配CPU/GPU，避免设备不兼容）
    try:
        model.load_state_dict(torch.load(ckpt_path, map_location=config.device))
    except RuntimeError as e:
        raise RuntimeError(f"权重文件加载失败！可能是模型结构与权重不匹配：{str(e)}\n请确认models/bert.py的Model类与训练时一致")
    
    # 3. 切换为评估模式（关闭dropout、BatchNorm，确保预测结果稳定）
    model.eval()
    print(f" 模型权重加载成功（设备：{config.device}，pad_size：{config.pad_size}）")
    return model


def preprocess_sentence(sentence, tokenizer, config):
    """
    预处理输入语句（核心修改：确保长度严格等于config.pad_size，增加调试信息）
    :param sentence: 用户输入的中文语句
    :param tokenizer: BERT分词器
    :param config: 模型配置类实例
    :return: 处理后的tensor元组（token_ids, None, mask），长度均为[1, config.pad_size]
    """
    # 处理边缘情况：空字符串
    if not sentence.strip():
        sentence = "[空语句]"
    
    # 1. 分词（BERT分词器会将中文拆分为单字，与训练时逻辑一致）
    tokens = tokenizer.tokenize(sentence)
    #print(f"\n预处理 原始语句：{sentence}")
   # print(f"预处理 分词结果：{tokens}（长度：{len(tokens)}）")
    
    # 2. 截断：超长时保留前 N-2 个token（预留[CLS]和[SEP]的位置，总长度=2+截断后长度）
    max_token_len = config.pad_size - 2  # 因为要加[CLS]（1个）和[SEP]（1个）
    if len(tokens) > max_token_len:
        tokens = tokens[:max_token_len]
        #print(f"预处理调试 超长截断后：{tokens}（长度：{len(tokens)}）")
    
    # 3. 补全特殊标记：必须是 [CLS] +  tokens + [SEP] 格式（BERT强制要求）
    tokens = ['[CLS]'] + tokens + ['[SEP]']
    #print(f"预处理调试 加特殊标记后：{tokens}（长度：{len(tokens)}）")
    
    # 4. 转Token ID（用训练时的词表，确保与训练一致）
    token_ids = tokenizer.convert_tokens_to_ids(tokens)
    #print(f"[预处理调试] Token ID（未补0）：{token_ids}（长度：{len(token_ids)}）")
    
    # 5. 补齐长度：用0填充到config.pad_size（关键！确保长度严格等于32）
    pad_len = config.pad_size - len(token_ids)
    if pad_len > 0:
        token_ids += [0] * pad_len  # 0是BERT词表中[PAD]的ID（与训练时一致）
    # 强制截断（防止极端情况：pad_len为负，理论上不会出现，增加保险）
    token_ids = token_ids[:config.pad_size]
   # print(f"[预处理调试] Token ID（补0后）：{token_ids}（长度：{len(token_ids)}）")
    
    # 6. 生成Attention Mask（关键！长度必须与token_ids一致）
    # mask规则：有效token（非[PAD]）为1，[PAD]为0
    mask = [1 if id != 0 else 0 for id in token_ids]
   # print(f"[预处理调试] Attention Mask：{mask}（长度：{len(mask)}）")
    
    # 7. 转为Tensor并增加Batch维度（模型要求输入格式：[batch_size, seq_len]，这里batch_size=1）
    token_ids = torch.tensor(token_ids, dtype=torch.long).unsqueeze(0).to(config.device)
    mask = torch.tensor(mask, dtype=torch.long).unsqueeze(0).to(config.device)
    
    # 验证维度（确保最终输入符合模型要求）
    assert token_ids.shape == (1, config.pad_size), f"Token ID维度错误！预期(1, {config.pad_size})，实际{token_ids.shape}"
    assert mask.shape == (1, config.pad_size), f"Mask维度错误！预期(1, {config.pad_size})，实际{mask.shape}"
    
    # 返回与Model.forward输入匹配的格式（x[0]=token_ids, x[2]=mask，x[1]为segment_ids，训练时未用故传None）
    return (token_ids, None, mask)


def predict_sentence(sentence, model, tokenizer, config):
    """
    预测单句的分类结果（增加异常捕获）
    :param sentence: 输入语句
    :param model: 加载好权重的模型
    :param tokenizer: BERT分词器
    :param config: 模型配置类实例
    :return: 预测类别名称、类别概率
    """
    try:
        # 1. 预处理语句（确保维度正确）
        input_data = preprocess_sentence(sentence, tokenizer, config)
        # 2. 模型预测（关闭梯度计算，加速+省显存）
        with torch.no_grad():
            output = model(input_data)  # 模型输出logits（shape: [1, num_classes]）
            prob = F.softmax(output, dim=1)  # 转概率（sum=1，方便判断可信度）
            pred_class_idx = torch.argmax(prob, dim=1).item()  # 取概率最大的类别索引
        # 3. 映射到类别名称（config.class_list与训练时完全一致，顺序不能改）
        pred_class_name = config.class_list[pred_class_idx]
        pred_prob = prob[0][pred_class_idx].item()  # 预测类别的概率值
        return pred_class_name, pred_prob
    except Exception as e:
        return f"预测失败：{str(e)}", 0.0


if __name__ == "__main__":
    # -------------------------- 1. 配置参数（与训练时严格一致！） --------------------------
    dataset = "THUCNews"  # 数据集名称（必须与训练时相同，用于加载class_list）
    ckpt_path = "./THUCNews/saved_dict/bert.ckpt"  # 权重文件路径（务必核对！）
    bert_pretrain_path = "./bert_pretrain"  # BERT预训练路径（需包含bert_config.json和vocab.txt）

    # 先检查关键路径是否存在（提前规避错误）
    required_paths = [
        (ckpt_path, "权重文件"),
        (bert_pretrain_path, "BERT预训练文件夹"),
        (f"{dataset}/data/class.txt", "类别列表文件")
    ]
    for path, desc in required_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"{desc}不存在！路径：{path}\n请按训练时的配置核对路径")

    # -------------------------- 2. 初始化核心组件（确保与训练一致） --------------------------
    # 加载配置（自动读取训练时的pad_size=32、class_list等参数）
    config = Config(dataset)
    print(f"加载配置成功：pad_size={config.pad_size}，类别数={config.num_classes}，设备={config.device}")
    
    # 加载BERT分词器（必须与训练时相同，避免分词逻辑差异）
    try:
        tokenizer = BertTokenizer.from_pretrained(bert_pretrain_path)
    except Exception as e:
        raise RuntimeError(f"BERT分词器加载失败！请确认{bert_pretrain_path}下有vocab.txt：{str(e)}")
    print(f"BERT分词器加载成功（词表大小：{len(tokenizer.vocab)}）")
    
    # 加载训练好的模型
    model = load_trained_model(config, ckpt_path)

    # -------------------------- 3. 测试输入语句（支持自定义句子） --------------------------
    # 示例测试语句（可替换成任意中文句子，包括超长句）
    test_sentences = [
        "大模型的RPOE位置编码技术的提出，使Transformer又一次迎来发展",
        "坚定不移跟党走",
        "中国足球比赛一直输",  # 超长句（测试截断）
        "A股持续标红",
        "火影忍者游戏很好玩",
        "研究生一年级是孩子人生中最重要的一年"  # 空语句（测试边缘情况）
    ]

    # 逐句预测并输出结果
    print("\n" + "=" * 60)
    print("BERT中文文本分类测试（基于bert.ckpt权重）")
    print("=" * 60)
    for idx, sent in enumerate(test_sentences, 1):
        pred_class, pred_prob = predict_sentence(sent, model, tokenizer, config)
        print(f"\n测试语句{idx}：{sent if sent.strip() else '[空语句]'}")
        print(f"预测类别：{pred_class}")
        print(f"预测概率：{pred_prob:.4f}")
    print("\n" + "=" * 60)