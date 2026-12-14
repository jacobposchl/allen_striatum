"""Trial-code substitution geometry across recordings with different neurons."""
import torch


@torch.no_grad()
def trial_substitution_harm(model, groups, states):
    """Donor states change; each recipient retains its own neuron features and target."""
    scores = states.new_empty((len(states), len(states)), dtype=torch.float32)
    start = 0
    for identities, targets, hidden in groups:
        # donor × recipient-neuron × time; broadcast across recipient trials.
        prediction = model.predict(identities, states).float()
        errors = ((prediction[None] - targets[:, None].float()).square()
                  * hidden[:, None]).sum(-1) / hidden.sum(-1)[:, None].clamp_min(1)
        count = len(targets)
        scores[start:start+count] = errors.mean(-1)
        start += count
    if start != len(states):
        raise ValueError('Recipient groups must match the concatenated trial states')
    harm = scores - scores.diagonal()[:, None]
    return (harm + harm.T) / 2


@torch.no_grad()
def neuron_substitution_harm(model, groups, states, weights):
    """Swap neuron codes across sessions, retaining each recipient's trial state.

    Groups use the same ordering as trial_substitution_harm. Targets already
    use each recipient neuron's fixed response scale; weights balance conditions.
    """
    identities = torch.cat([group[0] for group in groups])
    scores = states.new_empty((len(identities), len(identities)), dtype=torch.float32)
    neuron_start = trial_start = 0
    for (recipient, targets, hidden), weight in zip(groups, weights, strict=True):
        count = len(targets)
        prediction = model.predict(identities, states[trial_start:trial_start+count]).float()
        errors = ((prediction[:, None] - targets[:, :, None].float()).square()
                  * hidden[:, :, None]).sum(-1)/hidden.sum(-1)[:, :, None].clamp_min(1)
        scores[neuron_start:neuron_start+len(recipient)] = (errors*weight[:, None, None]).sum(0)/weight.sum()
        neuron_start += len(recipient)
        trial_start += count
    if trial_start != len(states):
        raise ValueError('Recipient groups must match trial states')
    harm = scores-scores.diagonal()[:, None]
    return (harm+harm.T)/2
