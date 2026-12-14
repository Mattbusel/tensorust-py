"""Apache Airflow provider for Tensorust (``pip install "tensorust[airflow]"``).

Airflow finds it through the ``apache_airflow_provider`` entry point, so the ``tensorust`` connection type
shows up in the UI after install.

    from tensorust.airflow.operators import TensorustScreenOperator, TensorustLLMPriceOperator

    screen = TensorustScreenOperator(
        task_id="screen_new_vendors",
        names=["Acme Supply LLC", "Huawei Technologies"],
        fail_on_hit=True,               # fail the task (and stop the pipeline) on a restricted-party hit
        tensorust_conn_id="tensorust_feed",
    )

Connection: type ``tensorust``, password = the API key, extra ``{"product": "feed"}`` (or ``prices``,
``router``). Without a connection the key is read from ``TENSORUST_<PRODUCT>_API_KEY``.
"""
from __future__ import annotations

from typing import Any, Dict


def get_provider_info() -> Dict[str, Any]:
    from .._http import VERSION

    return {
        "package-name": "tensorust",
        "name": "Tensorust",
        "description": "Tensorust APIs for Airflow: US restricted-party screening of vendor and customer lists, "
                       "LLM API prices, and LLM model routing.",
        "versions": [VERSION],
        "connection-types": [
            {"hook-class-name": "tensorust.airflow.hooks.TensorustHook", "connection-type": "tensorust"},
        ],
    }
