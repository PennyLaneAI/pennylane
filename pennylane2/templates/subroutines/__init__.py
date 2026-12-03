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
r"""
Subroutines are the most basic template, consisting of a collection of quantum operations, and not fulfilling
any of the characteristics of other templates (i.e. to prepare a specific state, to be repeated or to encode features).
"""

from .arbitrary_unitary import ArbitraryUnitary
from .time_evolution import (
    ApproxTimeEvolution,
    CommutingEvolution,
    QDrift,
    TrotterCDF,
    TrotterCGF,
    TrotterizedQfunc,
    TrotterProduct,
    TrotterVibronic,
    trotterize,
)
from .permute import Permute
from .qft import QFT
from .qpe import QuantumPhaseEstimation
from .qmc import QuantumMonteCarlo
from .grover import GroverOperator
from .hilbert_schmidt import HilbertSchmidt, LocalHilbertSchmidt
from .flip_sign import FlipSign
from .fable import FABLE
from .ffft import FFFT, TwoWireFFT
from .select import Multiplexer, Multiplexor, Select
from .prepselprep import PrepSelPrep
from .multix import MultiX
from .rz_layer import RZLayer
from .reflection import Reflection
from .qubitization import Qubitization
from .controlled_sequence import ControlledSequence
from .aqft import AQFT
from .amplitude_amplification import AmplitudeAmplification
from .qram import BBQRAM, HybridQRAM, SelectOnlyQRAM, FFQRAM
from .iqp import IQP
from .qrom import QROM
from .qrom_load import QROMLoad
from .select_swap import SelectSwap
from .alias_sampling import AliasSampling, UniformPrep, alias_sampling_wires
from .one_body_block_encoding import OneBodyBlockEncoding, one_body_block_encoding_wires
from .alias_sampling_thc import AliasSamplingTHC, alias_sampling_thc_wires
from .select_thc import SelectTHC, select_thc_wires
from .superposition_thc import SuperpositionTHC
from .qubitization_thc import QubitizationTHC, qubitization_thc_wires
from .gqsp import GQSP
from .select_pauli_rot import (
    MultiplexedRotation,
    SelectPauliRot,
    UniformlyControlledRotation,
)
from .qsvt import poly_to_angles, QSVT, qsvt, transform_angles

from .qchem import (
    AllSinglesDoubles,
    BasisRotation,
    FermionicDoubleExcitation,
    FermionicSingleExcitation,
    GivensPair,
    UCCSD,
    kUpCCGSD,
    BasisRotation,
    GivensPair,
    BasisRotationPair,
)
from .arithmetic import (
    PhaseAdder,
    Adder,
    Multiplier,
    OutAdder,
    OutMultiplier,
    OutSquare,
    SignedOutSquare,
    ModExp,
    OutPoly,
    SemiAdder,
    Elbow,
    TemporaryAND,
    Incrementer,
    SignedOutMultiplier,
    LeftClassicalComparator,
    LeftQuantumComparator,
)

__all__ = [
    "ArbitraryUnitary",
    "ApproxTimeEvolution",
    "BBQRAM",
    "CommutingEvolution",
    "QDrift",
    "TrotterCDF",
    "TrotterCGF",
    "TrotterizedQfunc",
    "TrotterProduct",
    "TrotterVibronic",
    "trotterize",
    "Incrementer",
    "LeftClassicalComparator",
    "LeftQuantumComparator",
    "IQP",
    "Permute",
    "QFT",
    "QuantumPhaseEstimation",
    "GroverOperator",
    "HilbertSchmidt",
    "HybridQRAM",
    "LocalHilbertSchmidt",
    "FlipSign",
    "BasisRotation",
    "GivensPair",
    "BasisRotationPair",
    "QuantumMonteCarlo",
    "FABLE",
    "FFFT",
    "TwoWireFFT",
    "Select",
    "Multiplexer",
    "Multiplexor",
    "SelectOnlyQRAM",
    "PrepSelPrep",
    "MultiX",
    "RZLayer",
    "Reflection",
    "Qubitization",
    "ControlledSequence",
    "AQFT",
    "AmplitudeAmplification",
    "QROM",
    "QROMLoad",
    "SelectSwap",
    "AliasSampling",
    "alias_sampling_wires",
    "AliasSamplingTHC",
    "alias_sampling_thc_wires",
    "SelectTHC",
    "select_thc_wires",
    "SuperpositionTHC",
    "QubitizationTHC",
    "qubitization_thc_wires",
    "UniformPrep",
    "OneBodyBlockEncoding",
    "one_body_block_encoding_wires",
    "GQSP",
    "SelectPauliRot",
    "MultiplexedRotation",
    "UniformlyControlledRotation",
    "poly_to_angles",
    "QSVT",
    "qsvt",
    "transform_angles",
    "FermionicDoubleExcitation",
    "FermionicSingleExcitation",
    "UCCSD",
    "AllSinglesDoubles",
    "kUpCCGSD",
    "PhaseAdder",
    "Adder",
    "Multiplier",
    "OutMultiplier",
    "SignedOutMultiplier",
    "OutAdder",
    "OutMultiplier",
    "OutSquare",
    "SignedOutSquare",
    "ModExp",
    "OutPoly",
    "SemiAdder",
    "Elbow",
    "TemporaryAND",
    "FFQRAM",
]
