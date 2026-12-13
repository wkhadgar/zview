# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

"""JLinkScraper: AbstractScraper backend driving a Segger J-Link probe via pylink."""

from collections.abc import Sequence

from pylink import JLink, JLinkException, JLinkInterfaces

from zview.backend.base import AbstractScraper, CoreState, ProbeConnectFailure, ProbeUnsupported

# The Cortex-M Debug Halting Control and Status Register, and its lockup bit.
_DHCSR = 0xE000EDF0
_S_LOCKUP = 1 << 19

# J-Link names sp, lr and pc by their numbers, as "R13 (SP)" or "R14".
_REGISTER_ALIASES = {"sp": "r13", "lr": "r14", "pc": "r15"}


class JLinkScraper(AbstractScraper):
    DEFAULT_PORT = 19020

    def __init__(self, target_mcu: str | None, frequency: int | None = None, ip: str | None = None):
        super().__init__(target_mcu)
        self.probe = JLink()
        # pylink takes the speed in kHz, and "auto" leaves it to the J-Link.
        self.speed = frequency // 1000 if frequency else "auto"
        self.ip_addr = ip
        # Breakpoint handles from the J-Link, keyed by address.
        self._breakpoints: dict[int, int] = {}
        # Each register's index, read from the J-Link once per connection.
        self._register_index: dict[str, int] | None = None
        if self.ip_addr and ":" not in self.ip_addr:
            self.ip_addr = f"{self.ip_addr}:{self.DEFAULT_PORT}"

    def connect(self):
        if self._is_connected:
            return

        try:
            self.probe.open(ip_addr=self.ip_addr) if self.ip_addr else self.probe.open()
        except JLinkException as e:
            raise ProbeConnectFailure(f"Unable to open JLink probe: {e}") from e

        self.probe.set_tif(JLinkInterfaces.SWD)

        try:
            self.probe.connect(self._target_mcu, speed=self.speed)
        except JLinkException as e:
            self.probe.close()
            raise ProbeConnectFailure(
                f"Unable to connect JLink to [{self._target_mcu}]: {e}"
            ) from e
        self._is_connected = True

    def disconnect(self):
        if not self._is_connected:
            return

        self.probe.close()
        self._is_connected = False
        self._register_index = None

    def read_bytes(self, at: int, amount: int) -> bytes:
        return bytes(self.probe.memory_read8(at, amount))

    def read8(self, at: int, amount: int = 1) -> Sequence[int]:
        return self.probe.memory_read8(at, amount)

    def read32(self, at: int, amount: int = 1) -> Sequence[int]:
        return self.probe.memory_read32(at, amount)

    def core_state(self) -> CoreState:
        """pylink reports a halt. A lockup shows only in the DHCSR, read while the core runs."""
        if self.probe.halted():
            return CoreState.HALTED
        dhcsr = self.probe.memory_read32(_DHCSR, 1)[0]
        return CoreState.LOCKED_UP if dhcsr & _S_LOCKUP else CoreState.RUNNING

    def halt(self) -> None:
        self.probe.halt()

    def resume(self) -> None:
        self.probe.restart()

    def read_core_registers(self, names: Sequence[str]) -> list[int]:
        if self._register_index is None:
            self._register_index = self._register_indices()
        indices = self._register_index
        try:
            wanted = [indices[_REGISTER_ALIASES.get(name, name)] for name in names]
        except KeyError as e:
            raise ProbeUnsupported(f"The J-Link has no register {e.args[0]}.") from None
        return self.probe.register_read_multiple(wanted)

    def set_breakpoint(self, at: int) -> None:
        self._breakpoints[at] = self.probe.hardware_breakpoint_set(at, thumb=True)

    def clear_breakpoint(self, at: int) -> None:
        if (handle := self._breakpoints.pop(at, None)) is not None:
            self.probe.breakpoint_clear(handle)

    def _register_indices(self) -> dict[str, int]:
        """Each register's index, by each word of its J-Link name in lower case."""
        indices = {}
        for index in self.probe.register_list():
            words = self.probe.register_name(index).replace("(", " ").replace(")", " ")
            for word in words.lower().split():
                indices.setdefault(word, index)
        return indices

    def read64(self, at: int, amount: int = 1) -> Sequence[int]:
        return self.probe.memory_read64(at, amount)
