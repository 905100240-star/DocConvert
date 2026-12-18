"""Formatting belongs to the originating characters, not a retyped cell."""

import unittest

import docx
from docx.oxml.ns import qn

from flowdoc.table_scripts import prepare_table_scripts, table_runs
from flowdoc.table_verify import verify_data_tables
from flowdoc.write import emit


def native(token, x, y, em, width, **kw):
    return {
        "source": "pdf",
        "text": token,
        "box": [x, y - em * 0.8, x + width, y + em * 0.2],
        "size": em,
        "y": y,
        **kw,
    }


def sample(spans, value):
    # Deliberately reverse the record order relative to the source baseline.
    for i, span in enumerate(spans):
        span["id"] = str(i)
    cell = {
        "r": 0,
        "c": 0,
        "rs": 1,
        "cs": 1,
        "text": value,
        "ids": [s["id"] for s in reversed(spans)],
    }
    table = {
        "kind": "table",
        "cells": [cell],
        "widths": [100],
        "heights": [50],
        "size": 10,
    }
    panel = {"kind": "panel", "rows": [[[table]]], "widths": [100]}
    return (
        {
            "pages": [
                {"source": spans, "sections": [{"columns": [{"blocks": [panel]}]}]}
            ]
        },
        cell,
        panel,
    )


class NativeTableScripts(unittest.TestCase):
    def test_scale_translation_scripts_and_whitespace(self):
        for zoom, delta in ((0.5, 60), (1, 0), (2.5, -100)):

            def at(s, x, y, em, w):
                return native(
                    s, x * zoom + delta, y * zoom + delta, em * zoom, w * zoom
                )

            ir, cell, _ = sample(
                [
                    at("λ", 0, 20, 10, 8),
                    at("β", 8, 22, 7, 5),
                    at(" i ", 8.2, 16, 7, 3),
                    at(" μ", 15, 20, 10, 10),
                    at("常", 0, 40, 10, 10),
                    at("注", 10, 36, 7, 7),
                ],
                "λβ i   μ\n常注",
            )
            self.assertEqual(prepare_table_scripts(ir), 1)
            self.assertEqual(prepare_table_scripts(ir), 1)
            runs = list(table_runs(cell))
            self.assertEqual("".join(s for s, p in runs), cell["text"])
            self.assertEqual(
                [(s, p) for s, p in runs if p], [("β", -1), ("i", 1), ("注", 1)]
            )

    def test_detached_and_ambiguous_evidence_stays_plain(self):
        for mark, value in [
            (native("q", 8, 20, 7, 5), "αq"),
            (native("q", 15, 16, 7, 5), "αq"),
            (native("q", 8, 4, 7, 5), "α\nq"),
            (native("q", 8, 16, 7, 5, source="ocr"), "αq"),
            (native("q", 8, 16, 7, 5, vertical=True), "αq"),
            (native("q", 8, 16, 7, 5), "αp"),
            (native("⁺", 8, 16, 7, 5), "α⁺"),
        ]:
            ir, cell, _ = sample([native("α", 0, 20, 10, 8), mark], value)
            self.assertEqual(prepare_table_scripts(ir), 0)
            self.assertEqual(list(table_runs(cell)), [(value, 0)])

    def test_nested_output_checks_script_direction(self):
        ir, cell, panel = sample(
            [
                native("K", 0, 20, 10, 9),
                native("−", 9, 16, 7, 4),
                native("ν", 13, 16, 7, 5),
            ],
            "K−ν",
        )
        self.assertEqual(prepare_table_scripts(ir), 1)
        doc = docx.Document()
        emit(doc, None, panel, 150, 1, 1, 0)
        self.assertEqual(verify_data_tables(ir, doc._element), 1)
        xml = doc._element
        nodes = list(xml.iter(qn("w:vertAlign")))
        self.assertEqual(len(nodes), 2)
        nodes[-1].set(qn("w:val"), "subscript")
        with self.assertRaises(ValueError):
            verify_data_tables(ir, xml)
