"""P16 test-only endpoint intervention. Use with one action sample per query.

The server supplies the cached Q192 basis, two coefficients from the P12
joint solver, and the features for the ten steps of *this* native call.
"""
def delta_map(basis, w1, w0):
    import torch
    dw = torch.as_tensor(w1, dtype=torch.float64, device='cpu').flatten() - torch.as_tensor(
        w0, dtype=torch.float64, device='cpu').flatten()
    return (basis.detach().cpu().double() @ dw).reshape(2, -1).float()


def virtual_endpoint(native, inputs, delta):
    import torch
    # inputs: the ten tensors captured at expert.action_out_proj input,
    # each from one action trajectory. Hand in only the 64 action positions.
    z = torch.stack([t.detach().reshape(64, -1).float() for t in inputs]).mean(0)
    correction = torch.nn.functional.linear(z, delta[:, :-1].to(z), delta[:, -1].to(z))
    return (native.float() + correction.reshape_as(native)).to(native.dtype)


def decision(arms, anchor):
    """Optional selector forward pass only, given four native terminal tuples per arm.

    arms maps an assignment ID to four dicts with typed success and termination.
    Missing/technical rows are not failures. Supply a complete group or emit unavailable.
    """
    def priority(arm):
        rows = arms[arm]
        return (-sum(int(x['success']) for x in rows),
                sum(x['termination'] == 'contact_at_fault' for x in rows),
                sum(x['termination'] == 'off_drivable' for x in rows),
                int(arm != anchor), arm)
    return min(arms, key=priority)
