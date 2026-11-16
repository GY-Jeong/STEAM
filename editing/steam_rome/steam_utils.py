import numpy as np
import matplotlib.pyplot as plt
import random
import math
# from easyeditor.evaluate.evaluate_utils import test_prediction_acc
import torch
import torch.nn.functional as F

from collections import defaultdict
from typing import List

def test_prediction_acc(model, tok, hparams, prompts, targets, device, locality=False, vanilla_generation=False):
    if vanilla_generation:
        if isinstance(prompts, str):
            prompts, targets = [prompts, ], [targets, ]
        results = []
        gen_token_list = []
        hidden_states = []
        for prompt, target_new in zip(prompts, targets):
            target_new_tokens = tok.encode(target_new, add_special_tokens=False)
            prompt_tok = tok(
                prompt,
                return_tensors="pt",
            ).to(f"cuda:{device}")
            gen_token = model.generate(
                input_ids=prompt_tok['input_ids'],
                attention_mask=prompt_tok['attention_mask'],
                max_new_tokens=len(target_new_tokens),
                pad_token_id=tok.eos_token_id,
                do_sample=False,
                use_cache=False,
                output_hidden_states=True,
                return_dict_in_generate=True,
            )
            gen_tokens = gen_token.sequences.detach().cpu().numpy().tolist()[0]
            gen_token_list.append(gen_tokens)
            hidden_states.append(gen_token.hidden_states)

            if locality:
                results.append(gen_token_list[-len(target_new_tokens):])
            else:
                results.append(np.mean(np.equal(target_new_tokens, gen_tokens[-len(target_new_tokens):])))
        return results, gen_token_list, target_new_tokens, hidden_states
    
def average_token(batch_hidden_states, do_print):
    # If an entity is split into several tokens, its vector is the mean of all its token vectors
    ent_states = []

    for hidden_states in batch_hidden_states:
        ent_state = np.mean(hidden_states, axis=0)
        ent_states.append(ent_state)
    
    ent_states = np.array(ent_states)
    
    if do_print:
        shape_org = (len(batch_hidden_states),) + batch_hidden_states[0].shape
        shape = ent_states.shape

        print(f'average_token() batch_hidden_states shape : (N, T, L, D) = {shape_org}')
        print(f'average_token() ent_states shape : (N, L, D) = {shape}\n')
    
    return ent_states


def plot_similarities(mean_to_original, mean_to_target):
    # Number of hidden states (e.g. 0-28, 29 for GPT-J)
    layers = range(29)
    
    # Minimum value used for the y-axis range
    min_value = min(torch.min(mean_to_original), torch.min(mean_to_target))
    y_min = (min_value // 0.1) * 0.1 # round down to a multiple of 0.1
    
    # Figure size
    plt.figure(figsize=(12, 6))
    
    # Draw the two curves
    plt.plot(layers, mean_to_original[0], label='Mean to Original', marker='o', linewidth=2)
    plt.plot(layers, mean_to_target[0], label='Mean to Target', marker='o', linewidth=2)
    
    # Labels and style
    plt.xlabel('Layer', fontsize=12)
    plt.ylabel('Cosine Similarity', fontsize=12)
    plt.title('Cosine Similarity Across Layers', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=10)
    
    # x-axis ticks
    plt.xticks(layers)
    
    # y-axis range (up to 1)
    plt.ylim(y_min, 1.05)
    
    # Show the figure
    plt.tight_layout()
    plt.show()



def get_hidden_states_for_triple_knowledge(model, tok, hparams, triple_knowledge, target_entity):
    # Hidden states of the existing knowledge (anchors) about the target entity
    valid_hidden_states = []
    prompts = [knowledge['prompt'] for knowledge in triple_knowledge]
    target_entities = [target_entity['str'] for _ in range(len(triple_knowledge))]
    result, gen_token_list, target_entity_token, hidden_states = test_prediction_acc(model, tok, hparams, prompts, target_entities, hparams.device, vanilla_generation=True)
    # Keep the hidden states only for the anchors the model recalls (result == 1)
    for (hidden_state, is_valid) in zip(hidden_states, result):
        if is_valid == 1.0:
            # hidden_states: (1, layer, batch, seq_len, hidden_size)
            # Keep only the needed part, as (layer, seq_len, hidden_size)
            target_hidden_states = torch.stack([
                layer_hidden_state.squeeze()[-len(target_entity_token):]
                for layer_hidden_state in hidden_state[0]
            ], dim=0)  # Stack along new layer dimension
            valid_hidden_states.append(target_hidden_states)
    
    # Convert to tensor with shape (valid_items, layers, target_entity_token_length, hidden_size)
    if len(valid_hidden_states)!=0:
        valid_hidden_states_tensor = torch.stack(valid_hidden_states, dim=0)
    else:
        valid_hidden_states_tensor = None
    return valid_hidden_states_tensor


def get_hidden_states_for_target_knowledge(model, tok, hparams, request, target_entity):
    prompt = request['prompt'].format(request['subject'])
    _, _, target_entity_token, hidden_states = test_prediction_acc(model, tok, hparams, prompt, target_entity['str'], hparams.device, vanilla_generation=True)
    hidden_states = hidden_states[0]
    
    # target_hidden_states = []

    target_hidden_states = torch.stack([
        layer_hidden_state.squeeze()[-len(target_entity_token):]
        for layer_hidden_state in hidden_states[0]
    ], dim=0)  # Stack along new layer dimension
    # valid_hidden_states.append(target_hidden_states)


    # for layer_hidden_state in hidden_states[0]:
    #     layer_hidden_state = torch.squeeze(layer_hidden_state).detach().cpu().numpy()
    #     # Get only the last tokens corresponding to target_entity_token length
    #     layer_hidden_state = layer_hidden_state[-len(target_entity_token):]
    #     target_hidden_states.append(layer_hidden_state)
    # # Convert list of (seq_len, hidden_size) arrays to (seq_len, layer, hidden_size) array
    # target_hidden_states = np.stack(target_hidden_states, axis=1)  # Stack along new layer dimension
    # print(original_target_hidden_states.shape)
    return target_hidden_states


def get_hidden_states_by_layer(model, tok, hparams, request, target_entity, triple_knowledge):
    all_hidden_states = get_hidden_states_for_triple_knowledge(model, tok, hparams, triple_knowledge, target_entity)
    if all_hidden_states is None and len(triple_knowledge)!=0:
        raise Exception
    
    if len(triple_knowledge)!=0:
        mean_hidden_states = torch.mean(all_hidden_states, dim=0)
    else:
        all_hidden_states = None
        mean_hidden_states = None
    
    target_hidden_states = get_hidden_states_for_target_knowledge(model, tok, hparams, request, target_entity)
    return all_hidden_states, mean_hidden_states, target_hidden_states

def compute_cosine_similarities(mean_states, all_states, original_target_states):
    """
    Compute the cosine similarities
    
    Args:
        mean_states: (token_cnt, layer, hidden_size) 
        all_states: (batch, layer, token_cnt, hidden_size)
        original_target_states: (token_cnt, layer, hidden_size)
    
    Returns:
        mean_to_original_sims: (token_cnt, layer) - mean cosine similarity between the mean state and all states
        mean_to_target_sim: (token_cnt, layer) - cosine similarity between the mean state and the original target state
    """
    # Convert numpy arrays to torch tensors
    mean_states = torch.from_numpy(mean_states)
    all_states = torch.from_numpy(all_states)
    original_target_states = torch.from_numpy(original_target_states)
    
    token_cnt, num_layers, hidden_size = mean_states.shape
    batch_size = all_states.shape[0]
    
    # Output tensors
    mean_to_original_sims = torch.zeros(token_cnt, num_layers)
    mean_to_target_sim = torch.zeros(token_cnt, num_layers)
    
    # Cosine similarity function
    cos = torch.nn.CosineSimilarity(dim=-1)
    
    for tok in range(token_cnt):
        for layer in range(num_layers):
            # 1. Similarity between mean_states and all_states
            mean_state = mean_states[tok, layer].unsqueeze(0)  # (1, hidden_size)
            all_states_tok = all_states[:, tok, layer]  # (batch, hidden_size)
            
            # Similarity for each batch item, then averaged
            similarities = cos(mean_state.expand(batch_size, -1), all_states_tok)
            mean_to_original_sims[tok, layer] = similarities.mean()
            
            # 2. Similarity between mean_states and original_target_states
            original_state = original_target_states[tok, layer]  # (hidden_size,)
            mean_to_target_sim[tok, layer] = cos(mean_state, original_state.unsqueeze(0))
    
    return mean_to_original_sims, mean_to_target_sim

def triplet_loss(P, A, N, alpha=1.0):
    d_pos = torch.norm(P - A, dim=-1)
    d_neg = torch.norm(P - N, dim=-1)
    return torch.clamp(d_pos - d_neg + alpha, min=0).mean()


def cosine_similarity_loss(P, Q):
    return 1 - F.cosine_similarity(P, Q, dim=-1).mean()

def calculate_loss(mean_hidden_states, target_hidden_states, original_target_hidden_states, range=None):
    if range is not None:
        mean_hidden_states = mean_hidden_states[:, range[0]:range[1], :]
        target_hidden_states = target_hidden_states[:, range[0]:range[1], :]
        original_target_hidden_states = original_target_hidden_states[:, range[0]:range[1], :]

    # mean_hidden_states = torch.from_numpy(mean_hidden_states)
    # target_hidden_states = torch.from_numpy(target_hidden_states)
    # original_target_hidden_states = torch.from_numpy(original_target_hidden_states)

    # loss = triplet_loss(mean_hidden_states, target_hidden_states, original_target_hidden_states)
    loss = cosine_similarity_loss(mean_hidden_states, target_hidden_states)

    return loss


def stratified_sample_by_key(
    items: List, 
    key_field: str, 
    n_samples: int
) -> List:
    """
    Balanced stratified sampling of a list of triple knowledge, stratified by the given key.
    
    Args:
        items (List[TripleKnowledge]): Triple knowledge to sample from
        key_field (str): Field used for stratification (e.g. 'relation_id')
        n_samples (int): Total number of samples
    
    Returns:
        List[TripleKnowledge]: Stratified sample of the triple knowledge
    """
    if not items:
        return []
    
    # Group the items by key
    groups = defaultdict(list)
    for item in items:
        key = item[key_field]
        groups[key].append(item)
    
    n_groups = len(groups)
    sampled_items = []
    
    # Base quota: total number of samples divided by the number of groups
    base_samples_per_group = math.floor(n_samples / n_groups)
    
    # Extra quota of each group, proportional to its size
    total_items = len(items)
    remaining_samples = n_samples - (base_samples_per_group * n_groups)
    
    # Sample from each group
    for group in groups.values():
        # Base quota
        n_group_samples = base_samples_per_group
        
        # Extra quota proportional to the group size
        if remaining_samples > 0:
            group_proportion = len(group) / total_items
            additional_samples = math.floor(remaining_samples * group_proportion)
            n_group_samples += additional_samples
        
        # Sample
        group_samples = random.sample(
            group, 
            min(n_group_samples, len(group))
        )
        sampled_items.extend(group_samples)
    
    # If fewer than n_samples were drawn, fill up from the remaining items
    if len(sampled_items) < n_samples:
        remaining_needed = n_samples - len(sampled_items)
        remaining_items = [item for item in items if item not in sampled_items]
        
        if remaining_items:
            additional_samples = random.sample(
                remaining_items,
                min(remaining_needed, len(remaining_items))
            )
            sampled_items.extend(additional_samples)
    
    # Shuffle the final result
    random.shuffle(sampled_items)
    
    return sampled_items
