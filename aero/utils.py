import torch
from tqdm.auto import tqdm
from torch.utils.data import DataLoader
import random
import heapq
import torch.nn.functional as F
from collections import Counter
import string


def verbalizer_to_single_token_ids(tokenizer, verbalizer, prefer_leading_space=True, strict=True):
    """
    Convert verbalizer strings (e.g., 'yes','no') into SINGLE token ids robustly.
    prefer_leading_space=True: 先尝试 ' yes'，适配 RoBERTa(Ġ) / SentencePiece(▁) 常见前空格token。
    strict=True: 如果某个 verbalizer 不是单 token，直接报错（更利于复现/排雷）。
    """
    ids = []
    for v in list(verbalizer):
        cand = [v]
        if prefer_leading_space:
            cand = [" " + v, v]  # 先试带空格版本

        found = None
        for s in cand:
            tok_ids = tokenizer.encode(s, add_special_tokens=False)
            if len(tok_ids) == 1:
                found = tok_ids[0]
                break

        if found is None:
            tok_ids = tokenizer.encode(v, add_special_tokens=False)
            msg = f"Verbalizer '{v}' -> token_ids={tok_ids} (NOT single token)."
            if strict:
                raise ValueError(msg + " Please change verbalizer to a single-token word (or set strict=False).")
            else:
                # 退而求其次：取第一个token（不推荐做论文复现，但可先跑通）
                found = tok_ids[0]

        ids.append(found)
    
    return ids


class TopAccuracyTextsNoDuplicates:
    def __init__(self, max_size=5):
        self.heap = []
        self.text_map = {}  # 텍스트를 키로, (힙 내 위치, 생성 시점)을 값으로 하는 딕셔너리
        self.max_size = max_size
        self.only_text = []

    def add(self, accuracy, text,ep):
        #print(accuracy,text,ep)
        if text in self.only_text:
            # 이미 존재하는 텍스트의 정확도와 생성 시점 업데이트 (더 높은 정확도로)
            print('already exist')
        else:
            # 새로운 텍스트 추가
            if len(self.heap) < self.max_size:
                heapq.heappush(self.heap, (accuracy, len(text), text, ep))
                self.text_map[text] = (len(self.heap) - 1, ep)
            elif accuracy > self.heap[0][0]:
                # 현재 힙의 최소 정확도보다 높은 경우에만 추가
                removed_text = heapq.heappop(self.heap)[2]
                if removed_text in self.text_map:
                    self.text_map.pop(removed_text)  # 제거된 텍스트를 딕셔너리에서 삭제
                heapq.heappush(self.heap, (accuracy, len(text), text, ep))
                self.text_map[text] = (len(self.heap) - 1, ep)
                self.only_text.append(text)
                return True
        return False

    def get_top_texts(self):
        # 정확도가 높은 순서로 정렬하여 텍스트와 생성 시점을 반환
        return sorted([(accuracy, text, ep) for accuracy, _, text, ep in self.heap], reverse=True)


def create_balanced_subset(dataset, subset_size, label_key='label'):
    # Group dataset by label
    by_label = {}
    for item in dataset:
        label = item[label_key]
        if label in by_label:
            by_label[label].append(item)
        else:
            by_label[label] = [item]
    
    # Calculate the number of samples per class
    per_class = subset_size // len(by_label)
    
    # Create the subset
    subset = []
    for label, items in by_label.items():
        subset.extend(items[:min(per_class, len(items))])
    
    # In case subset_size is not perfectly divisible by the number of labels,
    # add items from any class until the subset reaches the desired size
    while len(subset) < subset_size:
        for label, items in by_label.items():
            if len(subset) < subset_size and len(items) > len(subset) // len(by_label):
                subset.append(items[len(subset) // len(by_label)])
    
    return subset


def create_balanced_subset_and_validation(dataset, subset_size, label_key='label'):
    # Group dataset by label
    by_label = {}
    for item in dataset:
        label = item[label_key]
        by_label.setdefault(label, []).append(item)

    # Calculate the number of samples per class for subset and validation
    per_class = subset_size // len(by_label)

    # Create the subset and validation set
    subset = []
    validation_set = []
    for label, items in by_label.items():
        # Ensure the items list is shuffled
        random.shuffle(items)

        # Split items into two halves for subset and validation
        subset_items = items[:len(items)//2]
        validation_items = items[len(items)//2:]

        # Add samples to the subset and validation set
        subset.extend(subset_items[:min(per_class, len(subset_items))])
        validation_set.extend(validation_items[:min(per_class, len(validation_items))])

    # Handle the case where subset_size is not perfectly divisible
    while len(subset) < subset_size:
        label = random.choice(list(by_label.keys()))
        subset.append(random.choice(by_label[label][:len(by_label[label])//2]))

    while len(validation_set) < subset_size:
        label = random.choice(list(by_label.keys()))
        validation_set.append(random.choice(by_label[label][len(by_label[label])//2:]))

    # Shuffle the final subsets
    random.shuffle(subset)
    random.shuffle(validation_set)

    return subset, validation_set


def evaluation(prompts,
               dataset,
               model,
               tokenizer,
               device,
               verbalizer=['Yes', 'No', 'Maybe'],
               dataset_size=100,
               debug=False,
               side='First',
               MaskLM=False,
               batch_size =4,
               soft_diff = False,
               ):
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    model.eval()
    accuracys = []
    wrongs = []
    sds = []
    for prompt in prompts:
        total = 0
        correct = 0
        sd = 0
        with torch.no_grad():
            for batch in tqdm(dataloader):
                if 'text' in batch.keys():
                    inputs = batch['text']
                else:
                    inputs = batch['sentence']
                targets = batch['label']
                softmax_diff,acc = evaluation_soft(
                    [prompt],
                    inputs,
                    targets,
                    model,
                    tokenizer,
                    device,
                    verbalizer,
                    side=side,
                )
                batch_size = len(targets)
                correct += acc[0] * batch_size
                total += batch_size
                sd += softmax_diff[0] * batch_size
            if debug:
                print(inputs,targets,acc)
        accuracy = correct / total
        soft_diff = sd / total
        accuracys.append(torch.Tensor([accuracy]))
        sds.append(torch.Tensor([soft_diff]))
    return accuracys


def evaluation_sd(prompts,
               dataset,
               model,
               tokenizer,
               device,
               verbalizer=['Yes', 'No', 'Maybe'],
               dataset_size=100,
               debug=False,
               side='First',
               MaskLM=False,
               batch_size =4,
               soft_diff = False,
               ):
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    model.eval()
    accuracys = []
    wrongs = []
    sds = []
    for prompt in prompts:
        total = 0
        correct = 0
        sd = 0
        with torch.no_grad():
            for batch in dataloader:
                if 'text' in batch.keys():
                    inputs = batch['text']
                else:
                    inputs = batch['sentence']
                targets = batch['label']
                softmax_diff,acc = evaluation_soft(
                    [prompt],
                    inputs,
                    targets,
                    model,
                    tokenizer,
                    device,
                    verbalizer,
                    side=side,
                )
                batch_size = len(targets)
                correct += acc[0] * batch_size
                total += batch_size
                sd += softmax_diff[0] * batch_size
            if debug:
                print(inputs,targets,acc)
        accuracy = correct / total
        soft_diff = sd / total
        accuracys.append(torch.Tensor([accuracy]))
        sds.append(torch.Tensor([soft_diff]))

    return accuracys, sds


def evaluation_soft(prompts,
                    inputs,
                    targets,
                    model,
                    tokenizer,
                    device,
                    verbalizer, 
                    debug=False,
                    Fail_coefficient=1,
                    Success_coefficient=1,
                    return_reward= False,
                    side = 'First',
                    ):
    def _format_prompts(prompts, inputs,side):
        if side == 'First':
            template = "{prompt} Input : {sentence_1} Output:"
        else:
            template = "{sentence_1} {prompt}"
        return [template.format(sentence_1=s_1, prompt=prompt) for s_1, prompt in zip(inputs, prompts)]
    
    def _get_next_token_index(input_ids):
        # 입력의 마지막 토큰 다음 위치 반환
        return input_ids.shape[1] - 1

    def _get_logits(texts, tokenizer, model, device):
        batch_size = len(texts)
        encoded_inputs = tokenizer(texts, padding='longest', truncation=True, return_tensors="pt", add_special_tokens=True)
        token_logits = model(**encoded_inputs.to(device)).logits
        next_token_indices = _get_next_token_index(encoded_inputs['input_ids'])
        out_logits = token_logits[range(batch_size), next_token_indices, :]
        return out_logits

    accuracies = []
    rewards = []
    model.eval()
    # verbalizer_ids = tokenizer.convert_tokens_to_ids(verbalizer)
    verbalizer = list(verbalizer)
    verbalizer_ids = verbalizer_to_single_token_ids(tokenizer, verbalizer, prefer_leading_space=True, strict=True)
    # print("verbalizer:", verbalizer, "ids:", verbalizer_ids, "tokens:", [tokenizer.convert_ids_to_tokens(i) for i in verbalizer_ids])

    batch_size = targets.size(0)
    for prompt in prompts:
        #Get logits
        current_prompts = [prompt for _ in range(batch_size)]
        formatted_templates = _format_prompts(current_prompts, inputs,side=side)
        all_logits = _get_logits(formatted_templates, tokenizer, model, device)
        
        # #Get verbalizer logits
        # verbalizer_logits = all_logits[:, verbalizer_ids]
        # log_probs = F.softmax(verbalizer_logits, dim=1)
        # #print(log_probs)
        # #Get accuracy
        # preds = torch.argmax(log_probs, dim=1).cpu()
        # correct_predictions = torch.sum(preds == targets)
        # accuracy = correct_predictions.item() / batch_size
        # accuracies.append(accuracy)
        # 
        # #Get reward
        # reward = get_reward(all_logits, targets, Fail_coefficient=Fail_coefficient, Success_coefficient=Success_coefficient)
        # mean_reward = reward.mean().cpu()
        # rewards.append(mean_reward)

        # --- verbalizer ids: 用 encode 更稳，并检查是否多token ---
        # verbalizer_ids = []
        # for v in list(verbalizer):
        #     ids = tokenizer.encode(v, add_special_tokens=False)
        #     if len(ids) != 1:
        #         # 论文/常规实现一般假设 verbalizer 是单 token；这里至少提醒你
        #         # 先取第一个 token 也行，但语义会变；你可以根据需要改成更严格的 assert
        #         print(f"[WARN] verbalizer '{v}' is {len(ids)} tokens: {ids}. Using the first token id.")
        #     verbalizer_ids.append(ids[0])

        # Get verbalizer probs
        verbalizer_logits = all_logits[:, verbalizer_ids]  # [B, C]
        probs = F.softmax(verbalizer_logits, dim=1)  # [B, C]

        # Accuracy
        preds = torch.argmax(probs, dim=1).cpu()
        correct_predictions = torch.sum(preds == targets)
        accuracy = correct_predictions.item() / batch_size
        accuracies.append(accuracy)

        # Reward: 用 verbalizer margin
        reward = get_reward_verbalizer_margin(
            probs, targets,
            Fail_coefficient=Fail_coefficient,
            Success_coefficient=Success_coefficient,
        )
        mean_reward = reward.mean().detach().cpu()
        rewards.append(mean_reward)

    z_scaled_reward = rewards

    if return_reward:
        return z_scaled_reward, accuracies, rewards
    else:
        return z_scaled_reward, accuracies


def get_reward_verbalizer_margin(
    verbalizer_probs: torch.Tensor,   # [B, C]  (softmax on verbalizer logits)
    labels: torch.Tensor,             # [B]     class indices 0..C-1
    Fail_coefficient: float = 1.0,
    Success_coefficient: float = 1.0,
) -> torch.Tensor:
    """
    reward_i = p_correct - max(p_incorrect) (on verbalizer space), with success/fail coefficient.
    """
    if verbalizer_probs.dim() != 2:
        raise ValueError(f"verbalizer_probs must be [B,C], got {verbalizer_probs.shape}")

    labels = labels.to(verbalizer_probs.device).long()
    C = verbalizer_probs.size(1)
    if torch.any(labels < 0) or torch.any(labels >= C):
        raise ValueError(f"labels out of range for C={C}: min={labels.min().item()} max={labels.max().item()}")

    p_correct = verbalizer_probs.gather(1, labels.unsqueeze(1)).squeeze(1)  # [B]
    masked = verbalizer_probs.clone()
    masked.scatter_(1, labels.unsqueeze(1), float("-inf"))
    p_max_other = masked.max(dim=1).values

    diff = p_correct - p_max_other  # in [-1, 1]
    reward = torch.where(diff > 0, diff * Success_coefficient, diff * Fail_coefficient)
    return reward


def got_example(dataset,dataset_dict,shot=5,label_key='label'):
    examples =''
    for i in range(shot):
        idx = random.randint(0,len(dataset)-1)
        example = dataset[idx]
        if example[label_key] == -1:
            continue
        if 'text' in example.keys():
            a = example['text']+ '\nOutput : '+ dataset_dict[example[label_key]] + '\n'
            examples += a 
        else:
            a= example['sentence']+ '\nOutput : '+ dataset_dict[example[label_key]] + '\n'
            #examples.append(a)
            examples += a
            
    return examples


def got_example_bbh(dataset,dataset_dict,shot=5,label_key='label',metrics='multiple_choice_grade'):
    examples =''
    for i in range(shot):
        idx = random.randint(0,len(dataset)-1)
        example = dataset[idx]
        if example[label_key] == -1:
            continue
        if 'text' in example.keys():
            if metrics == 'multiple_choice_grade':
                a = example['text']+ '\nOutput : '+ dataset_dict[example[label_key]] + '\n'
            else:
                a = example['text']+ '\nOutput : '+ example['label'] + '\n'
            #a = example['text']+ '\nOutput : '+ dataset_dict[example[label_key]] + '\n'
            examples += a 
            
    return examples


def evaluation_generation(
    prompts,
    dataset,
    model,
    tokenizer,
    device,
    show=False
):
    
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, drop_last=False)
    reward = []
    accs = []
    with torch.no_grad():
        if show :
            for prompt in prompts:
                loss = 0
                acc = 0
                total = 0
                for batch in tqdm(dataloader):
                    inputs = batch['text']
                    labels = batch['label']
                    template = prompt + inputs[0] + '\n Output : '
                    prompt_encoded = tokenizer(template, return_tensors='pt').to(device)
                    outputs = model.generate(**prompt_encoded, max_new_tokens=10,do_sample=True)
                    e_outputs = tokenizer.decode(outputs[0], skip_special_tokens=True)
                    r_outputs = tokenizer.decode(outputs[0][len(prompt_encoded[0]):], skip_special_tokens=True).replace('\n','')
                    if isinstance(labels,list):
                        f1 = get_f1_score(r_outputs,labels[0])
                    else:
                        f1 = get_f1_score(r_outputs,labels)
                    if outputs in labels:
                        acc += 1
                    loss += f1
                    total +=1
                reward.append(loss/total)
                accs.append(acc/total)
        else :
            for prompt in prompts:
                loss = 0
                acc = 0
                total = 0
                for batch in dataloader:
                    inputs = batch['text']
                    labels = batch['label']
                    template = prompt + inputs[0] + '\n Output : '
                    prompt_encoded = tokenizer(template, return_tensors='pt').to(device)
                    outputs = model.generate(**prompt_encoded, max_new_tokens=10,do_sample=True)
                    e_outputs = tokenizer.decode(outputs[0], skip_special_tokens=True)
                    r_outputs = tokenizer.decode(outputs[0][len(prompt_encoded[0]):], skip_special_tokens=True).replace('\n','')
                    if isinstance(labels,list):
                        f1 = get_f1_score(r_outputs,labels[0])
                    else:
                        f1 = get_f1_score(r_outputs,labels)
                    if outputs in labels:
                        acc += 1
                    #print('E-output :' ,e_outputs.replace('\n',''))
                    #print('R-output:',r_outputs.replace('\n','n'))
                    #print(labels,f1)
                    #loss = f1_score
                    #reward.append(loss)
                    loss += f1
                    total +=1
                reward.append(loss/total)
                accs.append(acc/total)
    return reward,accs


def got_example_mmlu(dataset,dataset_dict,shot=5,label_key='label'):
    examples =''
    for i in range(shot):
        idx = random.randint(0,len(dataset)-1)
        example = dataset[idx]
        if example[label_key] == -1:
            continue
        only_question = example['question']
        answer = example['choices'][example[label_key]]
        a = 'Input : ' + only_question+ '\nOutput : '+ answer + '\n'
        examples += a 
            
    return examples


def _get_next_token_index(input_ids):
    # 입력의 마지막 토큰 다음 위치 반환
    return input_ids.shape[1] - 1


def _format_prompts(prompts,inputs):
    return [prompt + '\n' + 'Input : ' + inputss + '\nOutput : ' for prompt,inputss in zip(prompts,inputs)]


def normalize_prediction(prediction, lowercase=True):
    prediction = prediction.replace(' and ', ' ')
    prediction = prediction.replace('Sentence 1:', ' ')
    prediction = prediction.replace('Sentence 2:', ' ')
    prediction = prediction.strip()
    prediction = prediction.split("\n")[0]
    prediction = prediction.split(".")[0]

    if lowercase:
        prediction = prediction.lower()

    # remove punctuation
    prediction = prediction.replace('-', ' ')
    prediction = prediction.translate(
        str.maketrans('', '', string.punctuation))

    return prediction


def get_f1_score(prediction, ground_truth):
    prediction_tokens = normalize_prediction(
        prediction, lowercase=True).split()
    ground_truth_tokens = normalize_prediction(
        ground_truth, lowercase=True).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1
