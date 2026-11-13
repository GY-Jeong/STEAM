import os
import random
import sys

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import seaborn as sns
import torch
from sklearn.decomposition import PCA

# Reuse the editing code base (`editing/`) for models, editors and hidden-state probing
EDITING_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "editing")
if EDITING_DIR not in sys.path:
    sys.path.insert(0, EDITING_DIR)

from steam_pmet.steam_utils import test_prediction_acc  # noqa: E402


# ----------------------------------------------------------------------------
# Hidden states
# ----------------------------------------------------------------------------

def get_hidden_states_for_triple_knowledge(model, tok, hparams, triple_knowledge, target_entity):
    """
    Hidden states of the reference triples (semantic anchors) whose object the model recalls.

    Returns (valid_items, layers, target_entity_token_length, hidden_size) and the generated tokens.
    """
    batch_hidden_states = []
    prompts = [knowledge['prompt'] for knowledge in triple_knowledge]
    target_entities = [target_entity for _ in range(len(triple_knowledge))]
    result, gen_text_list, target_entity_token, hidden_states, _ = test_prediction_acc(
        model, tok, hparams, prompts, target_entities, hparams.device, vanilla_generation=True
    )
    for (hidden_state, is_valid) in zip(hidden_states, result):
        if is_valid == 1.0:
            # hidden_state[0]: hidden states of the prompt, one (1, seq_len, hidden_size) tensor per layer
            target_hidden_states = torch.stack([
                layer_hidden_state.squeeze()[-len(target_entity_token):]
                for layer_hidden_state in hidden_state[0]
            ], dim=0)
            batch_hidden_states.append(target_hidden_states)

    if len(batch_hidden_states) != 0:
        batch_hidden_states_tensor = torch.stack(batch_hidden_states, dim=0)
    else:
        batch_hidden_states_tensor = None
    return batch_hidden_states_tensor, gen_text_list


def get_hidden_states_for_target_knowledge(model, tok, hparams, sample, target_entity):
    """
    Hidden states of the edit prompt. Returns (layers, target_entity_token_length, hidden_size)
    and the generated text.
    """
    prompt = sample['requested_rewrite']['prompt'].format(sample['requested_rewrite']['subject'])
    _, gen_tokens, target_entity_token, hidden_states, _ = test_prediction_acc(
        model, tok, hparams, prompt, target_entity, hparams.device, vanilla_generation=True
    )
    target_hidden_states = torch.stack([
        layer_hidden_state.squeeze()[-len(target_entity_token):]
        for layer_hidden_state in hidden_states[0][0]
    ], dim=0)
    generated_target_text = tok.decode(gen_tokens[0], skip_special_tokens=True)
    return target_hidden_states, generated_target_text


def get_hidden_states_by_layer(model, tok, hparams, sample, triple_data, entity_to_triple_idx, knowledge_cnt=32):
    """
    Hidden states of `knowledge_cnt` randomly sampled anchors of the new target entity,
    their mean, and the edit prompt (before editing).
    """
    target_entity = sample['requested_rewrite']['target_new']['str']
    target_entity_id = sample['requested_rewrite']['target_new']['id']
    triple_knowledge = triple_data[entity_to_triple_idx[target_entity_id]]['recalled_fact']

    if target_entity[0] != " ":
        # Space required for correct tokenization
        target_entity = " " + target_entity

    if len(triple_knowledge) > knowledge_cnt:
        random.seed(42)
        triple_knowledge = random.sample(triple_knowledge, knowledge_cnt)

    triple_hidden_states, generated_triple_text = get_hidden_states_for_triple_knowledge(
        model, tok, hparams, triple_knowledge, target_entity
    )
    generated_triple_text = [tok.decode(t, skip_special_tokens=True) for t in generated_triple_text]
    if triple_hidden_states is None:
        raise ValueError(f"None of the {len(triple_knowledge)} anchors of {target_entity} is recalled")
    mean_hidden_states = torch.mean(triple_hidden_states, dim=0)

    target_hidden_states, generated_target_text = get_hidden_states_for_target_knowledge(
        model, tok, hparams, sample, target_entity
    )

    hidden_states = {
        # (token, layer, anchor, hidden)
        'triple_knowledge': triple_hidden_states.permute(2, 1, 0, 3),
        # (token, layer, hidden)
        'mean_of_triple_knowledge': mean_hidden_states.permute(1, 0, 2),
        'original_target_knowledge': target_hidden_states.permute(1, 0, 2),
    }
    generated_text = {
        'triple_knowledge': generated_triple_text,
        'original_target_knowledge': generated_target_text,
    }
    return hidden_states, generated_text, triple_knowledge


def compute_cosine_similarities(mean_states, target_states, original_target_states):
    """
    Args:
        mean_states: (token_cnt, layer, hidden_size), mean of the anchors
        target_states: (token_cnt, layer, hidden_size), edit prompt after editing
        original_target_states: (token_cnt, layer, hidden_size), edit prompt before editing
    Returns:
        mean_to_target_sim, mean_to_original_target_sim: (token_cnt, layer)
    """
    token_cnt, num_layers, _ = mean_states.shape
    mean_to_target_sim = torch.zeros(token_cnt, num_layers)
    mean_to_original_target_sim = torch.zeros(token_cnt, num_layers)
    cos = torch.nn.CosineSimilarity(dim=-1)

    for t in range(token_cnt):
        for layer in range(num_layers):
            mean_state = mean_states[t, layer].unsqueeze(0)
            mean_to_target_sim[t, layer] = cos(mean_state, target_states[t, layer].unsqueeze(0))
            mean_to_original_target_sim[t, layer] = cos(mean_state, original_target_states[t, layer].unsqueeze(0))

    return mean_to_target_sim, mean_to_original_target_sim


# ----------------------------------------------------------------------------
# 3D PCA of residual streams (Figures 1, 5 and 6)
# ----------------------------------------------------------------------------

def reduce_dim(triple_hidden_states, target_hidden_states, original_target_hidden_states):
    """
    Projects all hidden states of all layers into a shared 3D PCA space.
    Inputs follow the layout of `get_hidden_states_by_layer`; only the first target
    token is used (all targets of the analysis set are single-token).
    """
    target_hidden_states = target_hidden_states.unsqueeze(2)
    original_target_hidden_states = original_target_hidden_states.unsqueeze(2)
    data = torch.cat((triple_hidden_states, target_hidden_states, original_target_hidden_states), dim=2)

    data = data[0].permute(1, 0, 2).float().cpu().numpy()  # (N_total, L, D), first target token
    (N_total, L, D) = data.shape
    reduced_data = PCA(n_components=3).fit_transform(data.reshape(-1, D)).reshape(N_total, L, 3)

    N_triple = triple_hidden_states.shape[2]
    N_target = target_hidden_states.shape[2]
    reduced_triple = reduced_data[:N_triple]
    reduced_target_edited = reduced_data[N_triple:N_triple + N_target]
    reduced_target_original = reduced_data[N_triple + N_target:]
    return reduced_triple, reduced_target_edited, reduced_target_original


def plot_embeddings_3d_by_layer(
    triple_hidden_states,
    target_hidden_states,
    original_target_hidden_states,
    generated_triple_text,
    generated_target_text,
    generated_original_target_text,
    title,
    save_path,
):
    """
    Saves an interactive 3D plot (`pca.html`) and a static image (`pca.png`, needs kaleido)
    of the anchors, the edited fact and the original fact across layers.
    """
    reduced_triple, reduced_target_edited, reduced_target_original = reduce_dim(
        triple_hidden_states, target_hidden_states, original_target_hidden_states
    )
    (N, L, D) = reduced_triple.shape

    # Layer-wise colors; the last layer is highlighted in red
    base_colors = plt.cm.viridis(np.linspace(0, 1, L))
    colors_triple = [f'rgb({int(r*255)},{int(g*255)},{int(b*255)})' for r, g, b, _ in base_colors]
    colors_triple[-1] = 'rgb(255,0,0)'
    colors_target = [f'rgb({max(int(r*255)-100,0)},{max(int(g*255)-100,0)},{max(int(b*255)-100,0)})' for r, g, b, _ in base_colors]
    colors_target[-1] = 'rgb(180,0,0)'

    fig = go.Figure()
    for layer in range(1, L - 1):
        triple_layer_data = reduced_triple[:, layer, :]
        fig.add_trace(go.Scatter3d(
            x=triple_layer_data[:, 0], y=triple_layer_data[:, 1], z=triple_layer_data[:, 2],
            mode='markers',
            marker=dict(size=5, color=colors_triple[layer], opacity=0.7),
            hovertext=generated_triple_text, hoverinfo='text',
            name='Triple Knowledge', showlegend=(layer == 1),
        ))

        target_layer_data = reduced_target_edited[:, layer, :]
        fig.add_trace(go.Scatter3d(
            x=target_layer_data[:, 0], y=target_layer_data[:, 1], z=target_layer_data[:, 2],
            mode='markers',
            marker=dict(size=5, color=colors_target[layer], symbol='diamond', opacity=0.7),
            hovertext=generated_target_text, hoverinfo='text',
            name='Target Knowledge', showlegend=(layer == 1),
        ))

        orig_layer_data = reduced_target_original[:, layer, :]
        fig.add_trace(go.Scatter3d(
            x=orig_layer_data[:, 0], y=orig_layer_data[:, 1], z=orig_layer_data[:, 2],
            mode='markers',
            marker=dict(size=3, color=colors_target[layer], symbol='x', opacity=0.7),
            hovertext=generated_original_target_text, hoverinfo='text',
            name='Original Knowledge', showlegend=(layer == 1),
        ))

    fig.update_layout(
        title=f'3D Visualization of Data across Layers [ {title} ] with PCA',
        scene=dict(xaxis_title='Component 1', yaxis_title='Component 2', zaxis_title='Component 3'),
        width=1200,
        height=800,
        showlegend=True,
    )

    os.makedirs(save_path, exist_ok=True)
    fig.write_html(os.path.join(save_path, 'pca.html'))
    try:
        fig.write_image(os.path.join(save_path, 'pca.png'), width=1200, height=800)
    except Exception as e:
        print(f"Skipping static image export ({e}); install `kaleido` to enable it.")


# ----------------------------------------------------------------------------
# Layer-wise cosine similarity to the semantic anchors (Figure 4)
# ----------------------------------------------------------------------------

def plot_cosine_similarity(mean_to_target, mean_to_original, model_name, edit_layer=None, save_path=None):
    """
    Args:
        mean_to_target: (num_layers, num_data), similarity after editing
        mean_to_original: (num_layers, num_data), similarity before editing
        edit_layer: layer index to mark with a vertical line
    """
    plt.rcParams['font.family'] = 'serif'
    plt.figure(figsize=(8, 6))
    num_layers, num_data = mean_to_original.shape
    combined_min = min(np.min(mean_to_original.mean(axis=1)), np.min(mean_to_target.mean(axis=1)))

    # Remove the embedding layer and the last layer
    mean_to_original = mean_to_original[1:-1, :]
    mean_to_target = mean_to_target[1:-1, :]
    num_layers -= 2

    x = np.repeat(np.arange(1, num_layers + 1), num_data)
    sns.lineplot(x=x, y=mean_to_target.flatten(), label='After Editing', color='red',
                 errorbar='sd', marker='o', markersize=4, linewidth=2)
    sns.lineplot(x=x, y=mean_to_original.flatten(), label='Before Editing', color='blue',
                 errorbar='sd', marker='o', markersize=4, linewidth=2)

    is_gptj = 'gpt-j' in model_name.lower()
    if edit_layer is None:
        edit_layer = 5 if is_gptj else 17
    y_min = 0.7 if is_gptj else 0.8
    plt.vlines(x=edit_layer, ymin=y_min, ymax=1.0, color='black', linestyle='--')
    plt.text(edit_layer + 0.18, 0.97 if is_gptj else 0.98, 'Edit Layer',
             fontsize=14 if is_gptj else 10, ha='left', va='bottom', color='red')

    plt.xlabel('Layer', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=14, loc='upper right')
    plt.xlim([1, num_layers])
    ticks = list(range(0, num_layers + 1, 10))
    if num_layers not in ticks:
        ticks.append(num_layers)
    ticks[0] = 1
    plt.xticks(ticks, fontsize=14)
    plt.tick_params(axis='y', labelsize=14)

    y_lower = np.floor(combined_min * 10) / 10 - 0.1 if is_gptj else 0.6
    plt.ylim([y_lower, 1.05])
    plt.tight_layout()

    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
