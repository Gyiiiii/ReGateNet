import os
import numpy as np


def _ensure_two_channels(data):
    """Ensure data has at least 2 feature channels.
    If only 1 channel exists, duplicate it to make 2 channels.
    """
    if data.shape[-1] >= 2:
        return data
    return np.repeat(data, 2, axis=-1)

def _pick_flow_speed_bay(raw):
    """Select the (flow, speed) pair out of a PEMSBAY array.

    PEMSBAY ships with three channels.  Two layouts are common in the wild:

    * ``[flow, occupancy, speed]``  -- the canonical PeMS layout, also used by
      the PEMS04/08 files in this repo, so the flow/speed pair is ``[0, 2]``.
    * ``[flow, speed, time_of_day]`` -- some preprocessed copies already append
      the time-of-day index and drop occupancy, in which case the pair is
      ``[0, 1]``.

    Picking ``[0, 2]`` blindly on the second layout would feed the model a
    time-of-day ramp as if it were speed, so the layout is detected here: if
    the last channel is a monotone ``t % steps_per_day / steps_per_day`` ramp
    it is a time index, not a physical measurement.
    """
    if raw.shape[-1] < 3:
        return raw[:, :, [0, 1]].astype("float32")

    last = np.asarray(raw[: min(len(raw), 288 * 2), :, -1], dtype=np.float64)
    steps = 288
    tod = (np.arange(last.shape[0]) % steps) / float(steps)
    is_time_index = np.allclose(last, tod[:, None], atol=1e-6)
    if is_time_index:
        return raw[:, :, [0, 1]].astype("float32")
    return raw[:, :, [0, 2]].astype("float32")


def load_st_dataset(dataset):
    # output B, N, D
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_root = os.path.join(base_dir, '../data')
    dataset = str(dataset).strip().upper()

    if dataset == "MANCHESTER":
        data_path = os.path.join(data_root, 'Manchester/ManchesterDataFinall.npz')
        data = np.load(data_path)["data"][:, :, 0:2]
        data = np.where(np.isnan(data), 0, data)
    elif dataset == 'PEMS08':
        data_path = os.path.join(data_root, 'PEMS08/PEMS08.npz')
        raw = np.load(data_path)['data']
        if raw.shape[-1] >= 3:
            data = raw[:, :, [0, 2]].astype("float32")
        elif raw.shape[-1] >= 2:
            data = raw[:, :, [0, 1]].astype("float32")
        else:
            data = raw[:, :, [0]].astype("float32")
        data = _ensure_two_channels(data)  # ensure at least 2 channels
        data = np.where(np.isnan(data), 0, data)
    elif dataset == 'PEMS04':
        data_path = os.path.join(data_root, 'PEMS04/PEMS04.npz')
        raw = np.load(data_path)['data']
        if raw.shape[-1] >= 3:
            data = raw[:, :, [0, 2]].astype("float32")
        elif raw.shape[-1] >= 2:
            data = raw[:, :, [0, 1]].astype("float32")
        else:
            data = raw[:, :, [0]].astype("float32")
        data = _ensure_two_channels(data)
        data = np.where(np.isnan(data), 0, data)
    elif dataset == 'PEMS07':
        data_path = os.path.join(data_root, 'PEMS07/PEMS07.npz')
        raw = np.load(data_path)['data']
        if raw.shape[-1] >= 3:
            data = raw[:, :, [0, 2]].astype("float32")
        elif raw.shape[-1] >= 2:
            data = raw[:, :, [0, 1]].astype("float32")
        else:
            data = raw[:, :, [0]].astype("float32")
        data = _ensure_two_channels(data)
        data = np.where(np.isnan(data), 0, data)
    elif dataset == 'PEMSBAY':
        # data/PEMSBay/PEMSBAY_2022.npy : (52128, 325, 3) float64
        # 5-min sampling, 181 days, 288 steps/day.
        data_path = os.path.join(data_root, 'PEMSBay/PEMSBAY_2022.npy')
        raw = np.load(data_path, mmap_mode="r")
        data = _pick_flow_speed_bay(raw)
        data = _ensure_two_channels(data)
        data = np.where(np.isnan(data), 0, data)
    else:
        raise ValueError(
            f"Unsupported dataset: {dataset}. "
            f"Supported: MANCHESTER, PEMS04, PEMS07, PEMS08, PEMSBAY"
        )
    if len(data.shape) == 2:
        data = np.expand_dims(data, axis=-1)
    return data