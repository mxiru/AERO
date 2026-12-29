import os
import json
import random
from datasets import Dataset
from torch.utils.data import DataLoader
import torch
from tqdm.auto import tqdm
from collections import Counter
import string
import re


induce_data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'automatic_prompt_engineer/experiments/data/instruction_induction/raw/induce/')


eval_data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'automatic_prompt_engineer/experiments/data/instruction_induction/raw/execute/')


TASK_TO_METRIC = {'common_concept': 'f1', 'informal_to_formal': 'f1', 'orthography_starts_with': 'es',
                  'taxonomy_animal': 'es', 'synonyms': 'contains',
                    'dyck_languages': 'f1',
                    'gender_inclusive_sentences_german': 'f1',
                    'object_counting': 'f1',
                    'operators': 'f1',
                    'tense': 'f1',
                    'word_sorting': 'f1',
                    'word_unscrambling': 'f1',
                    'linguistics_puzzles': 'f1',}


default_metric = 'em'


def load_data(type, task):
    base_path = induce_data_path if type == 'induce' else eval_data_path
    path = base_path + task + '.json'
    with open(path, 'r') as f:
        data = json.load(f)

    examples = data['examples']
    num_examples = len(examples)

    inputs, outputs = [], []
    for i in range(num_examples):
        data = examples[str(i + 1)]
        if task == 'cause_and_effect':
            cause, effect = data['cause'], data['effect']
            # Pick an order randomly
            if random.random() < 0.5:
                input_ = f'Sentence 1: {cause} Sentence 2: {effect}'
            else:
                input_ = f'Sentence 1: {effect} Sentence 2: {cause}'
            output_ = cause
        elif task == 'common_concept':
            items = data['items']
            # Make comma separated list of items
            input_ = ', '.join(items[:-1])
            output_ = data['all_common_concepts']
        elif task == 'rhymes':
            input_, output_ = data['input'], data['other_rhymes']
        elif 'translation' in task:
            input_, output_ = data['input'], data['possible_translations']
        else:
            input_, output_ = data['input'], [data['output']]
        # 多标准答案，不能只取一个标准答案
        # if isinstance(output_, list):
        #     output_ = output_[0]
        output_ = _as_list_of_str(output_)  # 保留多答案
        if isinstance(input_, list):
            input_ = input_[0]
        inputs.append(input_)
        outputs.append(output_)

        # print('-------------------')
        # print('input_ : ', input_)
        # print('output_ : ', output_)
        # print('-------------------')
    return inputs, outputs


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


def load_ii_data(task):
    train_inputs, train_outputs = load_data('induce', task)
    test_inputs, test_outputs = load_data('execute', task)

    # Shuffle induce data ONCE before slicing to avoid order bias (e.g., diff: b=0 block first)
    if len(train_inputs) > 32:
        idx = list(range(len(train_inputs)))
        random.shuffle(idx)  # relies on your global seed (e.g., random.seed(args.seed)) for reproducibility

        # keep sizes the same as original: train=32, val=32 (64 total), non-overlapping
        train_idx = idx[:32]
        val_idx = idx[32:64] if len(idx) >= 64 else idx[32:]

        train_ds = Dataset.from_dict({
            'text': [train_inputs[i] for i in train_idx],
            'label': [train_outputs[i] for i in train_idx],
        })
        validation_ds = Dataset.from_dict({
            'text': [train_inputs[i] for i in val_idx],
            'label': [train_outputs[i] for i in val_idx],
        })
    else:
        train_ds = Dataset.from_dict({'text': train_inputs, 'label': train_outputs})
        validation_ds = train_ds

    test_ds = Dataset.from_dict({'text': test_inputs, 'label': test_outputs})
    return train_ds, test_ds, validation_ds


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


def get_em_score(prediction, ground_truth):
    prediction_normalized = normalize_prediction(prediction, lowercase=True)
    ground_truth_normalized = normalize_prediction(
        ground_truth, lowercase=True)
    return prediction_normalized == ground_truth_normalized


def get_exact_set_score(prediction, ground_truth):
    prediction_normalized = normalize_prediction(
        prediction, lowercase=True).split()
    ground_truth_normalized = normalize_prediction(
        ground_truth, lowercase=True).split()
    return int(set(prediction_normalized) == set(ground_truth_normalized))


def get_contains_score(prediction, ground_truth):
    prediction_normalized = normalize_prediction(prediction, lowercase=True)
    ground_truth_normalized = normalize_prediction(
        ground_truth, lowercase=True)
    if re.search(r'\b({0})\b'.format(ground_truth_normalized), prediction_normalized):
        return 1
    else:
        return 0


def _format_prompts(prompts,inputs):
    return [prompt + '\n' + 'Input : ' + inputss + '\nOutput : ' for prompt,inputss in zip(prompts,inputs)]


def _get_generated_text(inputs,outputs):
    new_outputs = []
    for i in range(len(inputs)):
        current_input = inputs[i]
        current_output = outputs[i]
        length = len(current_input)
        if len(current_output) > length:
            new_outputs.append(current_output[length:])
        else:
            new_outputs.append(current_output)
    return new_outputs


def _as_list_gt(gt):
    if isinstance(gt, (list, tuple)):
        return list(gt)
    return [gt]


def evaluation_ii_batch(
    prompt,
    dataset,
    target_model,
    target_tokenizer,
    device,
    meta_prompt,
    generation_kwargs,
    task,
    batch_size= 8,
    verbose=False,
):
    """Evaluate one prompt on a dataset split (II tasks).

    Returns average metric score over all examples.
    """
    total = 0
    scores = 0
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=ii_collate_fn)

    metric = TASK_TO_METRIC.get(task, default_metric)

    for batch in tqdm(dataloader, disable=not verbose):
        inputs = batch['text']
        labels = batch['label']

        prompts = [prompt] * len(inputs)
        prompted_inputs = _format_prompts(prompts, inputs)

        enc = target_tokenizer(
            prompted_inputs,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=512,
        )
        input_ids = enc.input_ids.to(device)
        attention_mask = enc.attention_mask.to(device)

        with torch.no_grad():
            outputs = target_model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **generation_kwargs,
            )

        generated_texts_ = target_tokenizer.batch_decode(outputs, skip_special_tokens=True)
        # robustly remove the prompt prefix (more stable than splitting on 'Output : ')
        generated_texts = _get_generated_text(prompted_inputs, generated_texts_)

        for i, (prediction, ground_truth) in enumerate(zip(generated_texts, labels)):
            gts = _as_list_gt(ground_truth)
            if metric == 'f1':
                score = max(get_f1_score(prediction, gt) for gt in gts)
            elif metric == 'em':
                score = max(get_em_score(prediction, gt) for gt in gts)
            elif metric == 'es':
                score = max(get_exact_set_score(prediction, gt) for gt in gts)
            elif metric == 'contains':
                score = max(get_contains_score(prediction, gt) for gt in gts)
            else:
                raise ValueError(f'Invalid metric {metric}')

            # if score == 0:
            #     print("\n[打零分的样例：WRONG CASE]")
            #     print("Task   :", task, "| Metric:", metric)
            #     print("Input  :", inputs[i])
            #     print("GT     :", ground_truth)
            #     print("Pred   :", prediction)
            #     print("Raw    :", generated_texts_[i])
            #     print("Tpl    :", prompted_inputs[i])
            #     print("-----")

            scores += score
            total += 1

        if verbose:
            # show only the last item in the batch to avoid flooding logs
            prediction = generated_texts[-1] if generated_texts else ""
            ground_truth = labels[-1] if labels else ""
            print('\nPrompt : \n', prompt)
            print('-------------------')
            print('\nGiven Input : \n', inputs[-1] if inputs else "")
            print('-------------------')
            print('\nTemplate : \n', prompted_inputs[-1] if prompted_inputs else "")
            print('-------------------')
            print('\nGenerated Text (full) : \n', generated_texts_[-1] if generated_texts_ else "")
            print('-------------------')
            print('\nPrediction : \n', prediction)
            print('-------------------')
            print('\nGround Truth : \n', ground_truth)
            print('-------------------')
            print('\nScore : \n', score)
            print('-------------------')

    return scores / total if total > 0 else 0.0


def got_example_ii(dataset, shot=5):
    examples = ''
    for i in range(shot):
        idx = random.randint(0, len(dataset) - 1)
        example = dataset[idx]

        gt = example['label']
        # label may be a list (multiple valid answers), pick one for demonstration
        if isinstance(gt, (list, tuple)):
            gt_str = gt[0] if len(gt) > 0 else ""
        else:
            gt_str = str(gt)
            
        # print('Input : ',example['text'])
        # print('Output : ',example['label'])
        a = 'Input : ' + str(example['text']) + '\nOutput : ' + gt_str
        examples += a + '\n'
    return examples


def ii_collate_fn(batch):
    # 不要让默认 collate 去 stack label（尤其 label 是 list 且长度不一致）
    return {
        "text": [ex["text"] for ex in batch],
        "label": [ex["label"] for ex in batch],
    }


def _as_list_of_str(x):
    if x is None:
        return [""]
    if isinstance(x, list):
        return [str(v) for v in x]
    return [str(x)]
