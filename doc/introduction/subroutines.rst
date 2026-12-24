.. role:: html(raw)
   :format: html

.. _intro_ref_temp:

Subroutines
===========

PennyLane2 provides a growing library of subroutines for common tasks, including
state preparation, data loading, quantum arithmetic, and more.

.. _intro_ref_temp_stateprep:

State preparation
-----------------

State preparation subroutines transform the zero state :math:`|0\dots 0 \rangle`
to another initial state, and are typically used as the first operation in a
circuit.

.. subroutine-table::
    :nosignatures:

    ~pennylane2.MPSPrep                        /_static/subroutine_thumbnails/mps_prep.svg
    ~pennylane2.MultiplexerStatePreparation    /_static/subroutine_thumbnails/multiplexer_state_prep.svg
    ~pennylane2.SumOfSlatersPrep               /_static/subroutine_thumbnails/sum_of_slaters_prep.svg
    ~pennylane2.PartialUnaryStatePreparation   /_static/subroutine_thumbnails/partial_unary_state_prep.svg
    ~pennylane2.UniformPrep                    /_static/subroutine_thumbnails/uniform_prep.svg
    ~pennylane2.AliasSampling                  /_static/subroutine_thumbnails/alias_sampling.svg
    ~pennylane2.PhaseGradientStatePrep         /_static/subroutine_thumbnails/phase_gradient_prep.svg

.. _intro_ref_temp_subroutines:

Arithmetic
----------------------

Quantum arithmetic subroutines enable in-place and out-place operations such as
addition an multiplication, as well as comparators.

.. subroutine-table::
    :nosignatures:

    ~pennylane2.SemiAdder                 /_static/subroutine_thumbnails/semi_adder.svg
    ~pennylane2.Adder                     /_static/subroutine_thumbnails/adder.svg
    ~pennylane2.PhaseAdder                /_static/subroutine_thumbnails/phase_adder.svg
    ~pennylane2.Incrementer               /_static/subroutine_thumbnails/incrementer.svg
    ~pennylane2.OutMultiplier             /_static/subroutine_thumbnails/out_multiplier.svg
    ~pennylane2.SignedOutMultiplier       /_static/subroutine_thumbnails/signed_out_multiplier.svg
    ~pennylane2.OutSquare                 /_static/subroutine_thumbnails/out_square.svg
    ~pennylane2.SignedOutSquare           /_static/subroutine_thumbnails/signed_out_square.svg
    ~pennylane2.LeftClassicalComparator   /_static/subroutine_thumbnails/left_classical_comparator.svg
    ~pennylane2.LeftQuantumComparator     /_static/subroutine_thumbnails/left_quantum_comparator.svg

.. _intro_ref_temp_qchem:

Other subroutines
-----------------

.. subroutine-table::
    :nosignatures:

    ~pennylane2.IQP                      /_static/subroutine_thumbnails/iqp.svg
    ~pennylane2.IQPEmbedding             /_static/subroutine_thumbnails/iqp_embedding.svg
    ~pennylane2.TrotterCDF               /_static/subroutine_thumbnails/trotter_product.svg
    ~pennylane2.TrotterCGF               /_static/subroutine_thumbnails/trotter_product.svg
    ~pennylane2.TrotterVibronic          /_static/subroutine_thumbnails/trotter_product.svg
    ~pennylane2.QuantumPhaseEstimation   /_static/subroutine_thumbnails/qpe.svg
    ~pennylane2.iterative_qpe            /_static/subroutine_thumbnails/iterative_qpe.svg
    ~pennylane2.ControlledSequence       /_static/subroutine_thumbnails/controlled_sequence.svg
    ~pennylane2.QFT                      /_static/subroutine_thumbnails/qft.svg
    ~pennylane2.AQFT                     /_static/subroutine_thumbnails/aqft.svg
    ~pennylane2.FlipSign                 /_static/subroutine_thumbnails/flip_sign.svg
    ~pennylane2.QSVT                     /_static/subroutine_thumbnails/qsvt.svg
    ~pennylane2.GQSP                     /_static/subroutine_thumbnails/gqsp.svg
    ~pennylane2.Select                   /_static/subroutine_thumbnails/select.svg
    ~pennylane2.OneBodyBlockEncoding     /_static/subroutine_thumbnails/one_body_block_encoding.svg
    ~pennylane2.QROM                     /_static/subroutine_thumbnails/qrom.svg
    ~pennylane2.SelectPauliRot           /_static/subroutine_thumbnails/select_pauli_rot.svg
    ~pennylane2.TemporaryAND             /_static/subroutine_thumbnails/temporary_and.svg
    ~pennylane2.BasisRotation            /_static/subroutine_thumbnails/basis_rotation.svg

Unsupported subroutines
-----------------------

Some subroutines from PennyLane v0.45.1 and lower are not supported in
PennyLane2. For an up-to-date list of unsupported operators, please consult
:ref:`unsupported operators <unsupported_classic_subroutines>`.
