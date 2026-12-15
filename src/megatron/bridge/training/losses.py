# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from functools import partial
from typing import Tuple

import torch
from megatron.core import parallel_state
from megatron.core.rerun_state_machine import get_rerun_state_machine


_DEFAULT_SPIKY_LOSS_FACTOR: float = 10.0


def validate_local_loss(loss: torch.Tensor, *, check_for_nan_in_loss: bool, check_for_spiky_loss: bool) -> None:
    """Run the rerun-state-machine NaN/Inf and spiky-loss checks on one rank's loss before the DP all-reduce."""
    rerun_state_machine = get_rerun_state_machine()
    if check_for_nan_in_loss:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isnan,
            message="found NaN in local forward loss calculation",
            tolerance=0.0,  # forward pass calculations are deterministic
            fatal=True,
        )
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isinf,
            message="found Inf in local forward loss calculation",
            tolerance=0.0,  # forward pass calculations are deterministic
            fatal=True,
        )
    if check_for_spiky_loss:
        spiky_loss_factor = getattr(rerun_state_machine, "spiky_loss_factor", _DEFAULT_SPIKY_LOSS_FACTOR)
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=partial(
                rerun_state_machine.is_unexpectedly_large,
                threshold=spiky_loss_factor,
                context="loss",
            ),
            message="Spiky loss",
            tolerance=0.0,  # forward pass calculations are deterministic
            fatal=False,
        )


def create_masked_next_token_loss_function(
    loss_mask: torch.Tensor, check_for_nan_in_loss: bool, check_for_spiky_loss: bool
) -> partial:
    """Create a partial loss function configured for masked next-token loss.

    This replaces the generic helper previously in utils/loss_utils.py.
    """

    return partial(
        masked_next_token_loss,
        loss_mask,
        check_for_nan_in_loss=check_for_nan_in_loss,
        check_for_spiky_loss=check_for_spiky_loss,
    )


def _is_reduced_lm_loss(output_tensor) -> bool:
    """Whether the model already reduced its loss: Megatron-Core's fused output layer and
    cross-entropy (MCORE_FUSED_LM_HEAD_CE=1) returns the scalars (loss, loss_sum, num_tokens)."""
    return (
        isinstance(output_tensor, tuple)
        and len(output_tensor) == 3
        and all(isinstance(t, torch.Tensor) and t.dim() == 0 for t in output_tensor)
    )


def _reduced_lm_loss(
    output_tensor: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    check_for_nan_in_loss: bool,
    check_for_spiky_loss: bool,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Loss-function output for a model that returns its mean loss over the micro-batch.

    The mean loss already carries the 1 / num_tokens normalization (its token gradient was
    computed with it), so this returns the two-element form, which Megatron-Core's schedule
    scales by context-parallel size / number of micro-batches instead of dividing by the
    number of tokens. Dividing by the context-parallel size here makes the result equal to
    that of the per-token-loss path, bitwise when both sizes are powers of two.
    """
    loss, loss_sum, num_tokens = output_tensor
    validate_local_loss(
        loss_sum, check_for_nan_in_loss=check_for_nan_in_loss, check_for_spiky_loss=check_for_spiky_loss
    )
    reporting_loss = torch.stack([loss_sum.detach(), num_tokens.detach()])
    cp_size = parallel_state.get_context_parallel_world_size()
    if cp_size > 1:
        loss = loss / cp_size
    return (loss, {"lm loss": reporting_loss})


def masked_next_token_loss(
    loss_mask: torch.Tensor,
    output_tensor: torch.Tensor | Tuple[torch.Tensor],
    check_for_nan_in_loss: bool = True,
    check_for_spiky_loss: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    """Loss function.

    Args:
        loss_mask: Used to mask out some portions of the loss
        output_tensor: The tensor with the losses. For LLaVAModel, this is a tuple of (losses, new_loss_mask)
        check_for_nan_in_loss: Whether to check for NaN values in the loss
        check_for_spiky_loss: Whether to check for spiky loss values

    Returns:
        tuple containing:
        - The loss scalar for this micro-batch
        - The number of non-padded tokens in this microbatch
        - A dict containing reporting metrics on the loss and number of tokens across
          the data parallel ranks
    """
    if _is_reduced_lm_loss(output_tensor):
        return _reduced_lm_loss(
            output_tensor, check_for_nan_in_loss=check_for_nan_in_loss, check_for_spiky_loss=check_for_spiky_loss
        )
    if isinstance(output_tensor, tuple):
        losses = output_tensor[0].view(-1).float()
        loss_mask = output_tensor[1].view(-1).float()
    else:
        losses = output_tensor.view(-1).float()
    loss_mask = loss_mask.view(-1).float()
    loss = torch.sum(losses * loss_mask)
    validate_local_loss(loss, check_for_nan_in_loss=check_for_nan_in_loss, check_for_spiky_loss=check_for_spiky_loss)

    num_tokens = loss_mask.sum().clone().detach().to(torch.int)
    reporting_loss = torch.cat([loss.clone().detach().view(1), num_tokens.view(1)])

    return (loss, num_tokens, {"lm loss": reporting_loss})
