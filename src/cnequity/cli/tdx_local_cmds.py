"""Commands that import local TongDaXin files without contacting a source."""

from __future__ import annotations

import json
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

import click
import polars as pl

from cnequity.cli._shared import (
    _cfg,
    apply_option,
    attach_log_file,
    attach_revision_retention,
    comma_option,
    comma_values,
    config_option,
    emit_json,
    parse_date_option,
)
from cnequity.cli.backfill_cmds import import_group
from cnequity.datasets.index_bars.source import symbols as index_symbols_from_registry
from cnequity.domain.schemas import PRIMARY_KEYS
from cnequity.i18n import N_, _
from cnequity.sources.tdx_local_day import (
    dataset_for_symbol,
    day_file_path,
    normalize_symbol,
    parse_day_file,
)

_PILOT_STOCKS = "600000.SH,000001.SZ,300750.SZ,688981.SH,920273.BJ"
_PILOT_INDICES = "000001.SH,399001.SZ,399006.SZ,000688.SH,000016.SH,000300.SH,000905.SH,000852.SH"


def _existing_keys(config, dataset: str, symbols: list[str], start: date, end: date):
    from cnequity.query.parquet_scan import has_dataset, scan_dataset

    if not has_dataset(config, dataset):
        return None
    return (
        scan_dataset(
            config,
            dataset,
            partition_col="trade_date",
            start=start,
            end=end,
            symbols=symbols,
        )
        .select([*PRIMARY_KEYS[dataset], "source"])
        .unique()
        .collect()
    )


def _protect_existing_keys(
    rows: pl.DataFrame, existing: pl.DataFrame | None, dataset: str
) -> tuple[pl.DataFrame, int, int]:
    if existing is None or existing.is_empty() or rows.is_empty():
        return rows, 0, 0
    keys = PRIMARY_KEYS[dataset]
    protected = existing.filter(pl.col("source") != "tdx_local").select(keys).unique()
    local = existing.filter(pl.col("source") == "tdx_local").select(keys).unique()
    remaining = rows.join(protected, on=keys, how="anti")
    replace_count = remaining.join(local, on=keys, how="semi").height
    return remaining, protected.height, replace_count


def _parse_symbols(value: str | None, flag: str, *, default: list[str] | None = None) -> list[str]:
    values = comma_values(value, flag)
    if values is None:
        values = default
    if not values:
        raise click.BadParameter(_("Select at least one symbol."), param_hint=flag)
    try:
        normalized = [normalize_symbol(item) for item in values]
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint=flag) from None
    if len(set(normalized)) != len(normalized):
        raise click.BadParameter(_("Symbols must not be repeated."), param_hint=flag)
    return normalized


@import_group.command("tdx-day")
@config_option
@click.option(
    "--root",
    "root_path",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help=N_("TongDaXin vipdoc directory containing sh, sz and bj folders."),
)
@click.option("--start", "start_str", required=True, help=N_("First trading date to import."))
@click.option("--end", "end_str", required=True, help=N_("Last trading date to import."))
@comma_option(
    "--symbols",
    "symbols_str",
    default=_PILOT_STOCKS,
    help=N_("Comma-separated stock symbols. Defaults to a small cross-board sample."),
)
@comma_option(
    "--indices",
    "indices_str",
    default=_PILOT_INDICES,
    help=N_("Comma-separated benchmark indices. Defaults to CNEquity's eight standard indices."),
)
@apply_option
def import_tdx_day(
    config_path: str,
    root_path: Path,
    start_str: str,
    end_str: str,
    symbols_str: str | None,
    indices_str: str | None,
    apply: bool,
) -> None:
    """Import local TongDaXin .day files; preview only unless --apply is set."""
    start = parse_date_option(start_str, "--start")
    end = parse_date_option(end_str, "--end")
    if start is None or end is None:
        raise click.BadParameter(_("Both --start and --end are required."))
    if start > end:
        raise click.BadParameter(_("--start must not be after --end."), param_hint="--start")

    stock_symbols = _parse_symbols(symbols_str, "--symbols", default=[])
    index_symbols = _parse_symbols(indices_str, "--indices", default=[])
    available_indices = set(index_symbols_from_registry())
    unknown_indices = sorted(set(index_symbols) - available_indices)
    if unknown_indices:
        raise click.BadParameter(
            _("Unsupported index symbol(s): {symbols}").format(symbols=", ".join(unknown_indices)),
            param_hint="--indices",
        )

    targets: list[tuple[str, str, Path]] = []
    for symbol in stock_symbols:
        try:
            dataset = dataset_for_symbol(symbol, available_indices)
        except ValueError as exc:
            raise click.BadParameter(str(exc), param_hint="--symbols") from None
        if dataset != "daily_bars":
            raise click.BadParameter(
                _("{symbol} is an index; pass it with --indices.").format(symbol=symbol),
                param_hint="--symbols",
            )
        targets.append((dataset, symbol, day_file_path(root_path, symbol)))
    for symbol in index_symbols:
        targets.append(("index_bars", symbol, day_file_path(root_path, symbol)))

    missing = [str(path) for _, _, path in targets if not path.is_file()]
    if missing:
        raise click.ClickException(
            _("Missing local .day file(s):\n{paths}").format(paths="\n".join(missing))
        )

    config = _cfg(config_path)
    fetched_at = datetime.now(timezone.utc)
    grouped_rows: dict[str, list[pl.DataFrame]] = {"daily_bars": [], "index_bars": []}
    symbol_groups: dict[str, list[str]] = {"daily_bars": [], "index_bars": []}
    files = []
    totals = {
        "records_read": 0,
        "rows_in_window": 0,
        "rows_invalid": 0,
        "rows_outside_window": 0,
        "duplicate_dates": 0,
        "out_of_order_dates": 0,
        "trailing_bytes": 0,
    }
    for dataset, symbol, path in targets:
        result = parse_day_file(path, symbol, dataset, start, end, fetched_at)
        files.append(
            {
                "dataset": dataset,
                "symbol": symbol,
                "file": str(path),
                "records_read": result.records_read,
                "rows_in_window": result.rows_in_window,
                "rows_invalid": result.rows_invalid,
                "rows_outside_window": result.rows_outside_window,
                "duplicate_dates": result.duplicate_dates,
                "out_of_order_dates": result.out_of_order_dates,
                "trailing_bytes": result.trailing_bytes,
            }
        )
        symbol_groups[dataset].append(symbol)
        if not result.rows.is_empty():
            grouped_rows[dataset].append(result.rows)
        for key in totals:
            totals[key] += getattr(result, key)

    frames = {
        dataset: pl.concat(parts, how="diagonal_relaxed")
        for dataset, parts in grouped_rows.items()
        if parts
    }
    rows_after_existing: dict[str, pl.DataFrame] = {}
    existing_skipped: dict[str, int] = {}
    local_rows_replaced: dict[str, int] = {}
    for dataset, rows in frames.items():
        existing = _existing_keys(config, dataset, symbol_groups[dataset], start, end)
        remaining, protected_count, replace_count = _protect_existing_keys(
            rows, existing, dataset
        )
        rows_after_existing[dataset] = remaining
        existing_skipped[dataset] = protected_count
        local_rows_replaced[dataset] = replace_count

    report = {
        "status": "preview" if not apply else "success",
        "mode": "local_files",
        "source": "tdx_local",
        "root": str(root_path),
        "start": start.isoformat(),
        "end": end.isoformat(),
        "apply": apply,
        "network_requests": 0,
        "files": files,
        "totals": totals,
        "datasets": {
            dataset: {
                "symbols": symbol_groups[dataset],
                "rows_parsed": frames.get(dataset, pl.DataFrame()).height,
                "rows_already_present": existing_skipped.get(dataset, 0),
                "rows_replacing_tdx_local": local_rows_replaced.get(dataset, 0),
                "rows_to_publish": rows_after_existing.get(dataset, pl.DataFrame()).height,
            }
            for dataset in ("daily_bars", "index_bars")
        },
        "published": [],
    }
    if not apply:
        emit_json(report, indent=2)
        click.echo(_("Preview only; add --apply to publish these rows."), err=True)
        return

    if totals["trailing_bytes"]:
        raise click.ClickException(
            _("At least one .day file has trailing bytes; fix or replace it before importing.")
        )

    rows_to_write = {
        dataset: rows for dataset, rows in rows_after_existing.items() if not rows.is_empty()
    }
    if not rows_to_write:
        emit_json(report, indent=2)
        click.echo(_("No new rows to publish."), err=True)
        return

    from cnequity.orchestrator.engine import JobEngine
    from cnequity.storage.repairs.publish import publish_staged
    from cnequity.storage.revisions import RevisionStore

    attach_log_file(config, "tdx-local-import")
    engine = JobEngine(config)
    run_id = engine.manifest.start_run(
        "tdx_local_import",
        {
            "source": "tdx_local",
            "root": str(root_path),
            "start": start.isoformat(),
            "end": end.isoformat(),
            "symbols": stock_symbols,
            "indices": index_symbols,
        },
    )
    rows_published = 0
    try:
        for dataset, rows in rows_to_write.items():
            publication = publish_staged(
                config,
                RevisionStore(
                    config.meta_root,
                    config.curated_root,
                    config.derived_root,
                    create=False,
                ),
                dataset,
                rows,
                run_id=run_id,
                metadata={
                    "source": "tdx_local",
                    "root": str(root_path),
                    "start": start.isoformat(),
                    "end": end.isoformat(),
                    "symbols": symbol_groups[dataset],
                },
                batch=f"tdx-local-{dataset}",
                partition_col="trade_date",
                symbols=frozenset(symbol_groups[dataset]),
            )
            if publication is not None:
                report["published"].append({"dataset": dataset, **publication})
                rows_published += rows.height
        engine.manifest.finish_run(
            run_id,
            "success",
            rows_read=totals["rows_in_window"],
            rows_written=rows_published,
        )
    except Exception as exc:
        engine.manifest.finish_run(run_id, "failed", error_message=str(exc))
        raise

    report["run_id"] = run_id
    report["status"] = "success"
    attach_revision_retention(config, report)
    emit_json(report, indent=2)
