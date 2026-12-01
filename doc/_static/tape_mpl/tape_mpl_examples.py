# Copyright 2018-2021 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
This file generates the images used in docstrings for``qp.circuit_drawer.tape_mpl``.
This makes it easier to keep docstrings up to date with the latest styling.

It is not intended to be used in any Continuous Integration, but save time and hassle
for developers when making any change that might impact the resulting figures.
"""

import pathlib
import matplotlib.pyplot as plt
import pennylane2 as qp


from pennylane2.drawer import tape_mpl, use_style as use_drawer_style

folder = pathlib.Path(__file__).parent


def default(tape):

    fig, ax = tape_mpl(tape)

    plt.savefig(folder / "default.png")
    plt.close()


def decimals():

    with qp.core.queuing.AnnotatedQueue() as tape2_queue:
        qp.RX(1.23456, wires=0)
        qp.Rot(1.2345, 2.3456, 3.456, wires=0)
        qp.expval(qp.PauliZ(0))

    tape2 = qp.core.qscript.QuantumScript.from_queue(tape2_queue)

    fig, ax = tape_mpl(tape2, decimals=2)
    plt.savefig(folder / "decimals.png")
    plt.close()


def wire_order(tape):

    fig, ax = tape_mpl(tape, wire_order=[3, 2, 1, 0])

    plt.savefig(folder / "wire_order.png")
    plt.close()


def show_all_wires(tape):

    fig, ax = tape_mpl(tape, wire_order=[4], show_all_wires=True)
    plt.savefig(folder / "show_all_wires.png")
    plt.close()


def rcparams(tape):

    plt.rcParams["patch.facecolor"] = "mistyrose"
    plt.rcParams["patch.edgecolor"] = "maroon"
    plt.rcParams["text.color"] = "maroon"
    plt.rcParams["font.weight"] = "bold"
    plt.rcParams["patch.linewidth"] = 4
    plt.rcParams["patch.force_edgecolor"] = True
    plt.rcParams["lines.color"] = "indigo"
    plt.rcParams["lines.linewidth"] = 5
    plt.rcParams["figure.facecolor"] = "ghostwhite"

    fig, ax = tape_mpl(tape, style="rcParams")

    plt.savefig(folder / "rcparams.png")
    plt.close()
    use_drawer_style("black_white")


def use_style(tape):

    fig, ax = tape_mpl(tape, style="sketch")

    plt.savefig(folder / "sketch_style.png")
    plt.close()
    use_drawer_style("black_white")


def wires_and_labels(tape):

    fig, ax = tape_mpl(
        tape, wire_options={"color": "teal", "linewidth": 5}, label_options={"size": 20}
    )

    plt.savefig(folder / "wires_labels.png")
    plt.close()


def per_wire_options(tape):
    wire_options = {
        "color": "teal",  # all wires but wire 2 will be teal
        "linewidth": 5,  # all wires but wire 2 will be bold
        2: {"color": "orange", "linestyle": "--"},  # wire 2 will be orange and dashed
    }
    fig, ax = tape_mpl(tape, wire_options=wire_options)
    plt.savefig(folder / "per_wire_options.png")
    plt.close()


def postprocessing(tape):

    fig, ax = tape_mpl(tape)
    fig.suptitle("My Circuit", fontsize="xx-large")

    options = {"facecolor": "white", "edgecolor": "#f57e7e", "linewidth": 6, "zorder": -1}
    box1 = plt.Rectangle((-0.5, -0.5), width=3.0, height=4.0, **options)
    ax.add_patch(box1)

    ax.annotate(
        "CSWAP",
        xy=(3, 2.5),
        xycoords="data",
        xytext=(3.8, 1.5),
        textcoords="data",
        arrowprops={"facecolor": "black"},
        fontsize=14,
    )

    plt.savefig(folder / "postprocessing.png")
    plt.close()


def mid_measure():
    with qp.queuing.AnnotatedQueue() as q:
        m0 = qp.measure(0)
        qp.Hadamard(1)
        qp.cond(m0, qp.PauliZ)(1)

    circuit = qp.tape.QuantumScript.from_queue(q)
    _ = tape_mpl(circuit)
    plt.savefig(folder / "mid_measure.png")
    plt.close()


if __name__ == "__main__":

    with qp.core.queuing.AnnotatedQueue() as tape_queue:
        qp.QFT(wires=(0, 1, 2, 3))
        qp.IsingXX(1.234, wires=(0, 2))
        qp.Toffoli(wires=(0, 1, 2))
        qp.CSWAP(wires=(0, 2, 3))
        qp.RX(1.2345, wires=0)
        qp.CRZ(1.2345, wires=(3, 0))
        qp.expval(qp.PauliZ(0))

    tape = qp.core.qscript.QuantumScript.from_queue(tape_queue)

    default(tape)
    decimals()
    wire_order(tape)
    show_all_wires(tape)
    use_style(tape)
    rcparams(tape)
    wires_and_labels(tape)
    per_wire_options(tape)
    postprocessing(tape)
    mid_measure()
