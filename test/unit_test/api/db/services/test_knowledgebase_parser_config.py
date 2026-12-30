#
#  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from api.db.services import knowledgebase_service
from api.db.services.knowledgebase_service import KnowledgebaseService


@pytest.fixture
def kb_model(monkeypatch):
    model = MagicMock()
    monkeypatch.setattr(knowledgebase_service, "DB", MagicMock())
    monkeypatch.setattr(KnowledgebaseService, "model", model)
    return model


def update_config(config):
    # Bypass the connection decorator so no external database is needed.
    KnowledgebaseService.update_parser_config.__func__.__wrapped__(KnowledgebaseService, "kb", config)


@pytest.mark.parametrize("initial", [{"table_column_names": None}, {"table_column_names": None, "field_map": None}, {}])
def test_table_config_initializes_null_fields_and_merges_multiple_files(kb_model, initial):
    stored = {**initial, "table_column_mode": "manual"}
    query = kb_model.select.return_value.where.return_value
    query.for_update.return_value.get_or_none.side_effect = lambda: SimpleNamespace(parser_config=deepcopy(stored))

    def save_config():
        nonlocal stored
        stored = deepcopy(kb_model.update.call_args.kwargs["parser_config"])

    kb_model.update.return_value.where.return_value.execute.side_effect = save_config

    first = {"table_column_names": ["item", "score"], "field_map": {"item_tks": "item", "score_long": "score"}}
    update_config(first)
    assert stored == {**first, "table_column_mode": "manual"}

    second = {"table_column_names": ["score", "notes"], "field_map": {"score_long": "score", "notes_tks": "notes"}}
    update_config(second)
    update_config(second)
    assert stored == {
        "table_column_names": ["item", "score", "notes"],
        "field_map": {"item_tks": "item", "score_long": "score", "notes_tks": "notes"},
        "table_column_mode": "manual",
    }
    assert knowledgebase_service.DB.atomic.call_count == query.for_update.call_count == 3


def test_table_config_missing_kb_does_not_write(kb_model):
    kb_model.select.return_value.where.return_value.for_update.return_value.get_or_none.return_value = None
    with pytest.raises(LookupError, match="not found"):
        update_config({"table_column_names": ["item"]})
    kb_model.update.assert_not_called()
