from typing import Dict, List, Tuple

import numpy as np
import torch
import random
from matplotlib.style import context
from transformers import AutoModelForCausalLM, AutoTokenizer

from rome import repr_tools
from util import nethook

from .steam_rome_hparams import STEAM_ROMEHyperParams
from .steam_utils import get_hidden_states_by_layer, calculate_loss, stratified_sample_by_key

import torch.nn.functional as F
def compute_v(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    request: Dict,
    hparams: STEAM_ROMEHyperParams,
    triple_knowledge: List[Dict],
    knowledge_cnt: int,
    layer: int,
    left_vector: torch.Tensor,
    context_templates: List[str],
    lambda_weight: float,
    alignment_range: Tuple[int, int]
) -> torch.Tensor:
    """
    Computes the value (right) vector for the rank-1 update.
    Runs a simple optimization procedure.
    """

    print("Computing right vector (v)")

    # Tokenize target into list of int token IDs
    target_ids = tok(request["target_new"]["str"], return_tensors="pt").to(f"cuda:{hparams.device}")["input_ids"][0]

    if target_ids[0] == tok.bos_token_id or target_ids[0] == tok.unk_token_id:
        target_ids = target_ids[1:]
    
    target_token_length = len(target_ids)
    # Compile list of rewriting and KL x/y pairs
    rewriting_prompts, kl_prompts = [
        context.format(request["prompt"]) + tok.decode(target_ids[:-1])
        for context in context_templates
    ], ["{} is a"]
    all_prompts = rewriting_prompts + kl_prompts

    input_tok = tok(
        [prompt.format(request["subject"]) for prompt in all_prompts],
        return_tensors="pt",
        padding=True,
    ).to(f"cuda:{hparams.device}")

    # Compute rewriting targets
    rewriting_targets = torch.tensor(-100, device=f"cuda:{hparams.device}").repeat(
        len(rewriting_prompts), *input_tok["input_ids"].shape[1:]
    )
    for i in range(len(rewriting_prompts)):
        ex_len = input_tok["attention_mask"][i].sum()
        rewriting_targets[i, ex_len - len(target_ids): ex_len] = target_ids

    # Compute indices of the tokens where the fact is looked up
    vanilla_input_prompts = [
        context.format(request["prompt"]).format(request['subject'])
        for context in context_templates
    ] + [f"{request['subject']} is a"]
    lookup_idxs = [
        find_fact_lookup_idx(
            prompt, request["subject"], tok, hparams.fact_token, verbose=(i == 0), input_prompt=vanilla_input_prompts[i]
        )
        for i, prompt in enumerate(all_prompts)
    ]

    # Finalize rewrite and loss layers
    loss_layer = max(hparams.v_loss_layer, layer)
    print(f"Rewrite layer is {layer}")
    print(f"Tying optimization objective to {loss_layer}")

    # Set up an optimization over a latent vector that, when output at the
    # rewrite layer, i.e. hypothesized fact lookup location, will induce the
    # target token to be predicted at the final layer.
    if hasattr(model.config, 'n_embd'):
        delta = torch.zeros((model.config.n_embd,),
                            requires_grad=True, device=f"cuda:{hparams.device}")
    else:
        delta = torch.zeros((model.config.hidden_size,),
                            requires_grad=True, device=f"cuda:{hparams.device}")
    target_init, kl_distr_init = None, None


    # triple_knowledge_sampled = random.sample(triple_knowledge, min(knowledge_cnt, len(triple_knowledge)))
    if len(triple_knowledge) > knowledge_cnt:
        triple_knowledge_sampled = stratified_sample_by_key(
            items=triple_knowledge,
            key_field='relation_id',
            n_samples=min(knowledge_cnt, len(triple_knowledge))
        )
    else:
        triple_knowledge_sampled = triple_knowledge

    # Inserts new "delta" variable at the appropriate part of the computation
    def edit_output_fn(cur_out, cur_layer):
        nonlocal target_init

        if cur_layer == hparams.mlp_module_tmp.format(layer):
            # Store initial value of the vector of interest
            if target_init is None:
                print("Recording initial value of v*")
                # Initial value is recorded for the clean sentence
                target_init = cur_out[0, lookup_idxs[0]].detach().clone()

            for i, idx in enumerate(lookup_idxs):
                if len(lookup_idxs) != len(cur_out):
                    cur_out[idx, i, :] += delta
                else:
                    cur_out[i, idx, :] += delta

        return cur_out

    # Optimizer
    opt = torch.optim.Adam([delta], lr=hparams.v_lr)
    nethook.set_requires_grad(False, model)

    # mean_hidden_states: (target_token_length, layer, hidden_size)
    # original_target_hidden_states: (target_token_length, layer, hidden_size)
    _, mean_hidden_states, original_target_hidden_states = get_hidden_states_by_layer(
        model, tok, hparams, request, request["target_new"], triple_knowledge_sampled
    )
    mean_hidden_states = mean_hidden_states.permute(1, 0, 2)
    original_target_hidden_states = original_target_hidden_states.permute(1, 0, 2)

    # Execute optimization
    # prev_target_hidden_states = None
    for it in range(hparams.v_num_grad_steps):
        opt.zero_grad()

        # Forward propagation
        with nethook.TraceDict(
            module=model,
            layers=[
                hparams.layer_module_tmp.format(loss_layer),
                hparams.mlp_module_tmp.format(layer),
            ],
            retain_input=False,
            retain_output=True,
            edit_output=edit_output_fn,
        ) as tr:
            output = model(**input_tok)
            logits = output.logits
            hidden_states = output.hidden_states

            if hparams.tok_padding_side == 'right':
                # Check the extracted tokens (for debugging)
                seq_lengths = input_tok.attention_mask.sum(dim=1)
                # print(f"seq_lengths: {seq_lengths}")
                # for batch_idx, length in enumerate(seq_lengths):
                #     actual_tokens = tok.convert_ids_to_tokens(
                #         input_tok.input_ids[batch_idx, length - target_token_length:length]
                #     )
                #     print(f"Last {target_token_length} tokens of batch {batch_idx}:", actual_tokens)
                target_hidden_states = torch.stack([
                    torch.stack([
                        batch[length - target_token_length:length, :] 
                        for batch, length in zip(layer[:1], seq_lengths[:1])
                    ], dim=0).mean(dim=0)
                        for layer in hidden_states
                    ]).permute(1, 0, 2)
            else:
                # Check the extracted tokens (for debugging)
                # for batch_idx in range(len(context_templates)):
                #     actual_tokens = tok.convert_ids_to_tokens(
                #         input_tok.input_ids[batch_idx, -target_token_length:]
                #     )
                #     print(f"Last {target_token_length} tokens of batch {batch_idx}:", actual_tokens)
                target_hidden_states = torch.stack([
                    torch.stack([batch[-target_token_length:, :] for batch in layer[:1]], dim=0).mean(dim=0)
                    for layer[:1] in hidden_states
                ]).permute(1, 0, 2)

            # # Compare the hidden states of the previous and current iterations
            # if prev_target_hidden_states is not None:
            #     for layer_idx in range(target_hidden_states.shape[1]):
            #         layer_diff = torch.norm(target_hidden_states[0, layer_idx] - prev_target_hidden_states[0, layer_idx])
            #         cos_sim = F.cosine_similarity(target_hidden_states[0, layer_idx].unsqueeze(0), 
            #                                     prev_target_hidden_states[0, layer_idx].unsqueeze(0))
            #         print(f"Layer {layer_idx} - L2 Distance: {layer_diff.item():.4f}, Cosine Similarity: {cos_sim.item():.4f}")
            
            # prev_target_hidden_states = target_hidden_states.detach().clone()

            # Compute distribution for KL divergence
            kl_logits = torch.stack(
                [
                    logits[i - len(kl_prompts), idx, :]
                    for i, idx in enumerate(lookup_idxs[-len(kl_prompts):])
                ],
                dim=0,
            )
            kl_log_probs = torch.nn.functional.log_softmax(kl_logits, dim=1)
            if kl_distr_init is None:
                kl_distr_init = kl_log_probs.detach().clone()

        # Compute loss on rewriting targets
        log_probs = torch.log_softmax(logits, dim=2)

        loss = torch.gather(
            log_probs,
            2,
            torch.where(rewriting_targets != -100,
                        rewriting_targets, 0).unsqueeze(2),
        ).squeeze(2)
        mask = (rewriting_targets != -100).float()

        # Aggregate total losses
        nll_loss_each = -(loss * mask).sum(1) / target_ids.size(0)
        nll_loss = nll_loss_each.mean()
        kl_loss = hparams.kl_factor * torch.nn.functional.kl_div(
            kl_distr_init, kl_log_probs, log_target=True, reduction="batchmean"
        )
        weight_decay = hparams.v_weight_decay * (
            torch.norm(delta) / torch.norm(target_init) ** 2
        )
        # weight_decay = hparams.v_weight_decay * torch.norm(delta) ** 2
       
        # Compare the hidden states of the target and the original target
        # for layer_idx in range(target_hidden_states.shape[1]):
        #     layer_diff = torch.norm(target_hidden_states[0, layer_idx] - original_target_hidden_states[0, layer_idx])
        #     cos_sim = F.cosine_similarity(target_hidden_states[0, layer_idx].unsqueeze(0),
        #                                 original_target_hidden_states[0, layer_idx].unsqueeze(0), dim=1)
        #     print(f"Layer {layer_idx} - Target vs Original L2 Distance: {layer_diff.item():.4f}, Cosine Similarity: {cos_sim.item():.4f}")
        
        if "gpt2-xl" in model.config._name_or_path.lower():
            cosine_loss = calculate_loss(mean_hidden_states, target_hidden_states, original_target_hidden_states, range=[alignment_range[0], alignment_range[1]])
        else:
            cosine_loss = calculate_loss(mean_hidden_states, target_hidden_states, original_target_hidden_states, range=[alignment_range[0], alignment_range[1]])
        # cosine_loss = cosine_similarity_loss(mean_hidden_states, target_hidden_states)
        # cosine_loss_factor = 3.0

        loss = nll_loss + kl_loss + weight_decay + lambda_weight * cosine_loss
        # loss = nll_loss + kl_loss + weight_decay
        print(
            f"loss {np.round(loss.item(), 3)} = {np.round(nll_loss.item(), 3)} + {np.round(kl_loss.item(), 3)} + {np.round(weight_decay.item(), 3)} + {np.round(cosine_loss.item(), 3)} "
            f"avg prob of [{request['target_new']['str']}] "
            f"{torch.exp(-nll_loss_each).mean().item()}"
        )
        if loss < 5e-2:
            break

        if it == hparams.v_num_grad_steps - 1:
            break

        # Backpropagate
        loss.backward()
        opt.step()

        # Project within L2 ball
        max_norm = hparams.clamp_norm_factor * target_init.norm()
        if delta.norm() > max_norm:
            with torch.no_grad():
                delta[...] = delta * max_norm / delta.norm()

    target = target_init + delta

    # Retrieve cur_input, the current input to the 2nd MLP layer, and
    # cur_output, the original output of the 2nd MLP layer.
    cur_input, cur_output = get_module_input_output_at_word(
        model,
        tok,
        layer,
        context_template=request["prompt"],
        word=request["subject"],
        module_template=hparams.rewrite_module_tmp,
        fact_token_strategy=hparams.fact_token,
    )

    # Solving the linear system to compute the right vector
    right_vector = (target - cur_output) / torch.dot(cur_input, left_vector)
    print(f"Delta norm: {(target - cur_output).norm().item()}")
    print(
        f"Change in target norm: {target_init.norm().item()} to {target.norm().item()} => {(target.norm() - target_init.norm()).item()}"
    )
    print(f"Division Factor: {torch.dot(cur_input, left_vector).item()}")
    print(f"Right vector norm: {right_vector.norm()}")

    return right_vector


def get_module_input_output_at_word(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    layer: int,
    context_template: str,
    word: str,
    module_template: str,
    fact_token_strategy: str,
) -> Tuple[torch.Tensor]:
    """
    Retrieves detached representations for a word at the input and
    output of a particular layer module.
    """

    word_repr_args = dict(
        model=model,
        tok=tok,
        layer=layer,
        module_template=module_template,
    )
    if "subject_" in fact_token_strategy and fact_token_strategy.index("subject_") == 0:
        subtoken = fact_token_strategy[len("subject_"):]
        l_input, l_output = repr_tools.get_reprs_at_word_tokens(
            track="both",
            subtoken=subtoken,
            context_templates=[context_template],
            words=[word],
            **word_repr_args,
        )
    elif fact_token_strategy == "last":
        l_input, l_output = repr_tools.get_reprs_at_idxs(
            track="both",
            contexts=[context_template.format(word)],
            idxs=[[-1]],
            **word_repr_args,
        )
    else:
        raise ValueError(f"fact_token={fact_token_strategy} not recognized")

    l_input, l_output = l_input[0], l_output[0]
    return l_input.detach(), l_output.detach()


def find_fact_lookup_idx(
    prompt: str,
    subject: str,
    tok: AutoTokenizer,
    fact_token_strategy: str,
    verbose=True,
    input_prompt=None
) -> int:
    """
    Computes hypothesized fact lookup index given a sentence and subject.
    """

    ret = None
    if fact_token_strategy == "last":
        ret = len(tok.encode(input_prompt)) - 1
    elif (
        "subject_" in fact_token_strategy and fact_token_strategy.index(
            "subject_") == 0
    ):
        ret = repr_tools.get_words_idxs_in_templates(
            tok=tok,
            context_templates=[prompt],
            words=[subject],
            subtoken=fact_token_strategy[len("subject_"):],
        )[0][0]
    else:
        raise ValueError(f"fact_token={fact_token_strategy} not recognized")

    sentence = prompt.format(subject)
    if verbose:
        print(
            f"Lookup index found: {ret} | Sentence: {sentence} | Token:",
            tok.decode(tok(sentence)["input_ids"][ret]),
        )

    return ret
