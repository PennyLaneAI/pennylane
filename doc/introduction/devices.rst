 .. role:: html(raw)
   :format: html

Supported devices
=================

Not all devices currently work with PennyLane2. Supported backend devices
include:

.. list-table::
  :widths: 20 80

  * - ``lightning.qubit``

    - A fast state-vector qubit simulator written with a C++ backend. See the
      `Lightning-Qubit documentation <https://docs.pennylane.ai/projects/lightning/en/stable/lightning_qubit/device.html>`__
      for more details, as well as its
      `Catalyst configuration file <https://github.com/PennyLaneAI/pennylane-lightning/blob/main/pennylane_lightning/lightning_qubit/lightning_qubit.toml>`__
      for natively supported instructions.

  * - ``lightning.kokkos``

    - A fast state-vector qubit simulator utilizing the Kokkos library for CPU and GPU accelerated
      circuit simulation. See the
      `Lightning-Kokkos documentation <https://docs.pennylane.ai/projects/lightning/en/stable/lightning_kokkos/device.html>`__
      for more details, as well as its
      `Catalyst configuration file <https://github.com/PennyLaneAI/pennylane-lightning/blob/main/pennylane_lightning/lightning_kokkos/lightning_kokkos.toml>`__
      for natively supported instructions.

  * - ``lightning.amdgpu``

    - A fast state-vector qubit simulator based on the ``lightning.kokkos`` device to give maximum performance on AMD GPUs. See the
      `Lightning-AMDGPU documentation <https://docs.pennylane.ai/projects/lightning/en/stable/lightning_amdgpu/device.html>`__
      for more details, as well as its
      `Catalyst configuration file <https://github.com/PennyLaneAI/pennylane-lightning/blob/main/pennylane_lightning/lightning_kokkos/lightning_kokkos.toml>`__
      (shared with ``lightning.kokkos``) for natively supported instructions.

  * - ``lightning.gpu``

    - A fast state-vector qubit simulator based on the `NVIDIA cuQuantum SDK <https://developer.nvidia.com/cuquantum-sdk>`__
      for the GPU-accelerated quantum simulation. See the
      `Lightning-GPU documentation <https://docs.pennylane.ai/projects/lightning/en/stable/lightning_gpu/device.html>`__
      for more details, as well as its
      `Catalyst configuration file <https://github.com/PennyLaneAI/pennylane-lightning/blob/main/pennylane_lightning/lightning_gpu/lightning_gpu.toml>`__
      for natively supported instructions.

  * - ``null.qubit``

    - A device that performs no numerical operations, useful for resource estimation and benchmarking.
      See the `NullQubit documentation <https://pennylane.ai/devices/null-qubit>`__ for more details.
