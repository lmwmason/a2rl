"""Extract the 500 Hz IMU, motor output, battery and mocap columns of TII Racing v3 piloted flights (CC BY 4.0)."""
import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from tools.prepare_mck_demos import PilotedArchive

COLUMNS = ["elapsed_time", "accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z",
           "thrust[0]", "thrust[1]", "thrust[2]", "thrust[3]",
           "channels_roll", "channels_pitch", "channels_thrust", "channels_yaw", "vbat",
           "drone_x", "drone_y", "drone_z", "drone_roll", "drone_pitch", "drone_yaw",
           "drone_velocity_linear_x", "drone_velocity_linear_y", "drone_velocity_linear_z",
           "drone_velocity_angular_x", "drone_velocity_angular_y", "drone_velocity_angular_z",
           *(f"drone_rot[{i}]" for i in range(9))]


def extract(archive, member, output):
    with archive.open(member) as raw:
        reader = csv.reader(io.TextIOWrapper(raw))
        header = next(reader)
        index = [header.index(name) for name in COLUMNS]
        rows = [[row[i] for i in index] for row in reader if len(row) > max(index)]
    data = np.array([[float(value) if value else np.nan for value in row] for row in rows])
    np.save(output, data)
    return data.shape


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("flights", nargs="+", help="for example 13p-trackRATM")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    archive = ZipFile(PilotedArchive())
    for flight in args.flights:
        member = f"piloted/flight-{flight}/flight-{flight}_500hz_freq_sync.csv"
        print(flight, extract(archive, member, args.out / f"{flight}.npy"), flush=True)
    (args.out / "columns.txt").write_text("\n".join(COLUMNS))


if __name__ == "__main__":
    main()
