"""Local Interactive Web Studio for the Optical Camera Compiler."""

from __future__ import annotations

import argparse
import json
import os
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from typing import Any, Optional

from .compiler import OpticalCompiler
from .models import SceneInput, TargetEngine
from .profiles import list_available_profiles, load_profile
from .presets import CAMERA_PRESETS, LENS_CATALOG

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Optical Camera Compiler // Master Studio Console</title>
  <style>
    :root {
      --bg-canvas: #07090c;
      --bg-surface: #0e1218;
      --bg-card: #141a23;
      --bg-card-hover: #1b2330;
      --bg-input: #090c10;
      --border-subtle: #1e2634;
      --border-focus: #3b82f6;
      --accent-cyan: #06b6d4;
      --accent-blue: #3b82f6;
      --accent-amber: #f59e0b;
      --accent-rose: #f43f5e;
      --accent-green: #10b981;
      --text-primary: #f8fafc;
      --text-secondary: #94a3b8;
      --text-muted: #64748b;
      --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
      --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, -apple-system, sans-serif;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background-color: var(--bg-canvas);
      color: var(--text-primary);
      font-family: var(--font-sans);
      line-height: 1.5;
      overflow-x: hidden;
      min-height: 100vh;
    }

    /* Top Navigation */
    header {
      background: var(--bg-surface);
      border-bottom: 1px solid var(--border-subtle);
      padding: 0.85rem 2rem;
      display: flex;
      justify-content: space-between;
      align-items: center;
      position: sticky;
      top: 0;
      z-index: 100;
      backdrop-filter: blur(12px);
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 0.85rem;
    }
    .brand-logo {
      width: 28px;
      height: 28px;
      background: linear-gradient(135deg, var(--accent-cyan), var(--accent-blue));
      border-radius: 6px;
      display: flex;
      align-items: center;
      justify-content: center;
      box-shadow: 0 0 16px rgba(6, 182, 212, 0.35);
    }
    .brand-logo svg {
      width: 16px;
      height: 16px;
      color: #000;
    }
    .brand-title {
      font-size: 1.05rem;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      display: flex;
      align-items: center;
      gap: 0.5rem;
    }
    .brand-tag {
      font-size: 0.65rem;
      background: rgba(6, 182, 212, 0.15);
      border: 1px solid rgba(6, 182, 212, 0.3);
      color: var(--accent-cyan);
      padding: 1px 6px;
      border-radius: 4px;
      font-family: var(--font-mono);
      font-weight: 600;
    }
    .brand-subtitle {
      font-size: 0.72rem;
      color: var(--text-muted);
      font-family: var(--font-mono);
    }
    .status-badge {
      display: flex;
      align-items: center;
      gap: 0.5rem;
      background: rgba(16, 185, 129, 0.1);
      border: 1px solid rgba(16, 185, 129, 0.25);
      color: var(--accent-green);
      font-size: 0.72rem;
      font-family: var(--font-mono);
      padding: 0.3rem 0.75rem;
      border-radius: 9999px;
    }
    .pulse-dot {
      width: 6px;
      height: 6px;
      background: var(--accent-green);
      border-radius: 50%;
      animation: pulse 2s infinite;
    }
    @keyframes pulse {
      0%, 100% { opacity: 1; transform: scale(1); }
      50% { opacity: 0.3; transform: scale(0.85); }
    }

    /* SCENARIO BAR (ORGANIZED BY CAMERA STYLE & AMBIENT STYLE + BUILD YOUR OWN) */
    .scenario-bar {
      background: #0b0e14;
      border-bottom: 1px solid var(--border-subtle);
      padding: 0.85rem 2rem;
      display: flex;
      flex-direction: column;
      gap: 0.65rem;
    }
    .scenario-controls-container {
      display: flex;
      align-items: center;
      gap: 1rem;
      width: 100%;
      flex-wrap: wrap;
    }
    .scenario-select-group {
      display: flex;
      align-items: center;
      gap: 0.5rem;
      flex: 1;
      min-width: 320px;
    }
    .scenario-label {
      color: var(--accent-amber);
      font-family: var(--font-mono);
      font-size: 0.72rem;
      white-space: nowrap;
      text-transform: uppercase;
      font-weight: 700;
      letter-spacing: 0.06em;
      display: flex;
      align-items: center;
      gap: 0.35rem;
    }
    .scenario-select {
      background: var(--bg-card);
      border: 1px solid #2d3748;
      color: var(--text-primary);
      padding: 0.48rem 0.85rem;
      border-radius: 6px;
      font-size: 0.8rem;
      font-family: inherit;
      font-weight: 500;
      flex: 1;
      cursor: pointer;
      transition: all 0.15s ease;
      min-width: 240px;
    }
    .scenario-select:focus {
      border-color: var(--accent-amber);
      box-shadow: 0 0 0 2px rgba(245, 158, 11, 0.2);
    }
    .scenario-select optgroup {
      font-weight: 700;
      color: var(--accent-cyan);
      background: #111827;
      padding: 4px 0;
    }
    .scenario-select option {
      font-weight: normal;
      color: #e2e8f0;
      background: #0f172a;
      padding: 4px 6px;
    }
    .btn-surprise {
      background: rgba(245, 158, 11, 0.12);
      border: 1px solid rgba(245, 158, 11, 0.35);
      color: var(--accent-amber);
      padding: 0.48rem 1rem;
      border-radius: 6px;
      font-size: 0.75rem;
      font-family: var(--font-mono);
      font-weight: 700;
      cursor: pointer;
      white-space: nowrap;
      transition: all 0.15s ease;
      display: flex;
      align-items: center;
      gap: 0.4rem;
    }
    .btn-surprise:hover {
      background: var(--accent-amber);
      color: #000;
      box-shadow: 0 0 12px rgba(245, 158, 11, 0.4);
    }
    .scenario-hint {
      font-size: 0.72rem;
      color: var(--text-muted);
      font-family: var(--font-mono);
      display: flex;
      align-items: center;
      gap: 0.5rem;
    }
    .scenario-hint strong {
      color: var(--text-secondary);
    }

    /* AI RIG ADVISOR: YOUR PROMPT & RECOMMENDATIONS DRAWER */
    .scenario-prompt-advisor-group {
      display: flex;
      align-items: center;
      gap: 0.5rem;
      flex: 1.6;
      min-width: 360px;
    }
    .advisor-tag {
      background: rgba(168, 85, 247, 0.18);
      color: #d8b4fe;
      border: 1px solid rgba(168, 85, 247, 0.35);
      font-size: 0.58rem;
      padding: 0.12rem 0.38rem;
      border-radius: 4px;
      font-weight: 700;
      letter-spacing: 0.05em;
    }
    .advisor-input-wrap {
      display: flex;
      align-items: center;
      gap: 0.35rem;
      flex: 1;
    }
    .scenario-prompt-input {
      background: #111827;
      border: 1px solid #3b82f6;
      color: #ffffff;
      padding: 0.48rem 0.85rem;
      border-radius: 6px;
      font-size: 0.82rem;
      font-family: inherit;
      font-weight: 500;
      flex: 1;
      min-width: 200px;
      transition: all 0.15s ease;
    }
    .scenario-prompt-input:focus {
      outline: none;
      border-color: #60a5fa;
      box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.25);
    }
    .btn-advisor-action {
      background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%);
      border: 1px solid rgba(139, 92, 246, 0.5);
      color: #ffffff;
      padding: 0.48rem 0.95rem;
      border-radius: 6px;
      font-size: 0.75rem;
      font-family: var(--font-mono);
      font-weight: 700;
      cursor: pointer;
      white-space: nowrap;
      transition: all 0.15s ease;
      display: flex;
      align-items: center;
      gap: 0.35rem;
      box-shadow: 0 2px 8px rgba(37, 99, 235, 0.35);
    }
    .btn-advisor-action:hover {
      background: linear-gradient(135deg, #1d4ed8 0%, #6d28d9 100%);
      box-shadow: 0 4px 14px rgba(124, 58, 237, 0.5);
      transform: translateY(-1px);
    }
    .btn-advisor-action:active {
      transform: translateY(0);
    }
    .btn-advisor-compile {
      background: linear-gradient(135deg, #059669 0%, #10b981 100%);
      border: 1px solid rgba(16, 185, 129, 0.5);
      color: #ffffff;
      padding: 0.48rem 0.95rem;
      border-radius: 6px;
      font-size: 0.75rem;
      font-family: var(--font-mono);
      font-weight: 700;
      cursor: pointer;
      white-space: nowrap;
      transition: all 0.15s ease;
      display: flex;
      align-items: center;
      gap: 0.35rem;
      box-shadow: 0 2px 8px rgba(16, 185, 129, 0.35);
    }
    .btn-advisor-compile:hover {
      background: linear-gradient(135deg, #047857 0%, #059669 100%);
      box-shadow: 0 4px 14px rgba(16, 185, 129, 0.5);
      transform: translateY(-1px);
    }
    .btn-advisor-compile:active {
      transform: translateY(0);
    }
    .rig-advisor-drawer {
      background: #080c14;
      border: 1px solid rgba(139, 92, 246, 0.35);
      border-radius: 8px;
      padding: 1rem 1.25rem;
      display: flex;
      flex-direction: column;
      gap: 0.85rem;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.55);
      animation: fadeInDown 0.25s ease forwards;
    }
    @keyframes fadeInDown {
      from { opacity: 0; transform: translateY(-8px); }
      to { opacity: 1; transform: translateY(0); }
    }
    .advisor-drawer-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      border-bottom: 1px solid rgba(255, 255, 255, 0.08);
      padding-bottom: 0.65rem;
    }
    .advisor-drawer-title-row {
      display: flex;
      align-items: center;
      gap: 0.65rem;
      flex-wrap: wrap;
    }
    .advisor-drawer-icon {
      font-size: 1.15rem;
    }
    .advisor-drawer-title {
      font-size: 0.86rem;
      font-weight: 700;
      color: #fff;
      letter-spacing: 0.04em;
    }
    .advisor-gate-badge {
      background: rgba(16, 185, 129, 0.12);
      border: 1px solid rgba(16, 185, 129, 0.35);
      color: var(--accent-green, #10b981);
      font-family: var(--font-mono);
      font-size: 0.68rem;
      font-weight: 700;
      padding: 0.2rem 0.55rem;
      border-radius: 4px;
      display: flex;
      align-items: center;
      gap: 0.3rem;
    }
    .btn-advisor-close {
      background: transparent;
      border: 1px solid rgba(255, 255, 255, 0.15);
      color: var(--text-muted);
      border-radius: 4px;
      font-size: 0.8rem;
      width: 26px;
      height: 26px;
      display: flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .btn-advisor-close:hover {
      background: rgba(239, 68, 68, 0.2);
      color: #f87171;
      border-color: rgba(239, 68, 68, 0.4);
    }
    .advisor-cards-container {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 1rem;
    }
    .advisor-card {
      background: #0d1322;
      border-radius: 8px;
      border: 1px solid var(--border-subtle);
      padding: 1rem;
      display: flex;
      flex-direction: column;
      gap: 0.75rem;
      transition: all 0.2s ease;
      position: relative;
    }
    .advisor-card:hover {
      transform: translateY(-2px);
      box-shadow: 0 6px 20px rgba(0, 0, 0, 0.4);
    }
    .advisor-card-rank-1 {
      border-color: rgba(245, 158, 11, 0.4);
      background: linear-gradient(180deg, rgba(245, 158, 11, 0.05) 0%, #0d1322 100%);
    }
    .advisor-card-rank-1:hover {
      border-color: rgba(245, 158, 11, 0.75);
    }
    .advisor-card-rank-2 {
      border-color: rgba(6, 182, 212, 0.4);
      background: linear-gradient(180deg, rgba(6, 182, 212, 0.05) 0%, #0d1322 100%);
    }
    .advisor-card-rank-2:hover {
      border-color: rgba(6, 182, 212, 0.75);
    }
    .advisor-card-rank-3 {
      border-color: rgba(168, 85, 247, 0.4);
      background: linear-gradient(180deg, rgba(168, 85, 247, 0.05) 0%, #0d1322 100%);
    }
    .advisor-card-rank-3:hover {
      border-color: rgba(168, 85, 247, 0.75);
    }
    .advisor-card-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.5rem;
    }
    .advisor-tier-badge {
      font-size: 0.68rem;
      font-family: var(--font-mono);
      font-weight: 700;
      padding: 0.25rem 0.55rem;
      border-radius: 4px;
      letter-spacing: 0.04em;
    }
    .tier-gold {
      background: rgba(245, 158, 11, 0.15);
      color: #fbbf24;
      border: 1px solid rgba(245, 158, 11, 0.4);
    }
    .tier-silver {
      background: rgba(6, 182, 212, 0.15);
      color: #38bdf8;
      border: 1px solid rgba(6, 182, 212, 0.4);
    }
    .tier-bronze {
      background: rgba(168, 85, 247, 0.15);
      color: #c084fc;
      border: 1px solid rgba(168, 85, 247, 0.4);
    }
    .advisor-card-title {
      font-size: 0.90rem;
      font-weight: 700;
      color: #ffffff;
      line-height: 1.3;
    }
    .advisor-specs-grid {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 0.4rem;
    }
    .advisor-spec-pill {
      background: rgba(255, 255, 255, 0.03);
      border: 1px solid rgba(255, 255, 255, 0.06);
      border-radius: 4px;
      padding: 0.35rem 0.5rem;
      font-size: 0.7rem;
      color: var(--text-secondary);
      line-height: 1.25;
    }
    .advisor-spec-pill strong {
      color: #cbd5e1;
      display: block;
      font-size: 0.64rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      margin-bottom: 0.1rem;
    }
    .advisor-scene-box {
      background: rgba(0, 0, 0, 0.35);
      border: 1px solid rgba(255, 255, 255, 0.06);
      border-radius: 5px;
      padding: 0.55rem;
      font-size: 0.72rem;
      color: #cbd5e1;
      line-height: 1.35;
      max-height: 95px;
      overflow-y: auto;
    }
    .advisor-rationale-box {
      font-size: 0.7rem;
      color: var(--text-muted);
      line-height: 1.3;
      font-style: italic;
    }
    .advisor-gate-telemetry {
      background: rgba(16, 185, 129, 0.08);
      border: 1px solid rgba(16, 185, 129, 0.22);
      color: #34d399;
      font-size: 0.65rem;
      font-family: var(--font-mono);
      padding: 0.3rem 0.5rem;
      border-radius: 4px;
      display: flex;
      align-items: center;
      gap: 0.3rem;
    }
    .advisor-card-actions {
      display: flex;
      gap: 0.45rem;
      margin-top: auto;
      padding-top: 0.4rem;
    }
    .btn-apply-compile {
      flex: 2;
      background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%);
      border: 1px solid rgba(124, 58, 237, 0.4);
      color: #fff;
      font-weight: 700;
      font-size: 0.74rem;
      padding: 0.45rem 0.7rem;
      border-radius: 5px;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 0.3rem;
      transition: all 0.15s ease;
    }
    .btn-apply-compile:hover {
      background: linear-gradient(135deg, #1d4ed8 0%, #6d28d9 100%);
      box-shadow: 0 3px 10px rgba(124, 58, 237, 0.4);
    }
    .btn-apply-form {
      flex: 1;
      background: rgba(255, 255, 255, 0.05);
      border: 1px solid rgba(255, 255, 255, 0.12);
      color: #e2e8f0;
      font-weight: 600;
      font-size: 0.72rem;
      padding: 0.45rem 0.5rem;
      border-radius: 5px;
      cursor: pointer;
      transition: all 0.15s ease;
      text-align: center;
    }
    .btn-apply-form:hover {
      background: rgba(255, 255, 255, 0.1);
      color: #fff;
    }

    /* Main Grid Layout */
    .container {
      display: grid;
      grid-template-columns: 530px 1fr;
      min-height: calc(100vh - 120px);
    }
    @media (max-width: 1200px) {
      .container { grid-template-columns: 1fr; }
    }

    /* Left Console Panel */
    .rig-panel {
      background: var(--bg-surface);
      border-right: 1px solid var(--border-subtle);
      padding: 1.5rem;
      display: flex;
      flex-direction: column;
      gap: 1.15rem;
      overflow-y: auto;
      max-height: calc(100vh - 120px);
    }
    .panel-section {
      background: var(--bg-card);
      border: 1px solid var(--border-subtle);
      border-radius: 8px;
      padding: 1.1rem;
      display: flex;
      flex-direction: column;
      gap: 0.85rem;
      transition: border-color 0.15s ease;
    }
    .panel-section:focus-within {
      border-color: #2e3a4e;
    }
    .section-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 1px solid rgba(255, 255, 255, 0.05);
      padding-bottom: 0.45rem;
    }
    .section-title {
      font-size: 0.74rem;
      font-family: var(--font-mono);
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--accent-cyan);
      display: flex;
      align-items: center;
      gap: 0.45rem;
    }
    .section-meta {
      font-size: 0.67rem;
      color: var(--text-muted);
      font-family: var(--font-mono);
    }

    .field-group {
      display: flex;
      flex-direction: column;
      gap: 0.35rem;
    }
    .field-row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 0.65rem;
    }
    label {
      font-size: 0.69rem;
      color: var(--text-secondary);
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      display: flex;
      justify-content: space-between;
    }
    label span.hint {
      color: var(--text-muted);
      font-weight: normal;
      text-transform: none;
    }

    input[type="text"], textarea, select {
      background: var(--bg-input);
      border: 1px solid var(--border-subtle);
      color: var(--text-primary);
      padding: 0.55rem 0.7rem;
      border-radius: 6px;
      font-family: inherit;
      font-size: 0.82rem;
      transition: all 0.15s ease;
      width: 100%;
    }
    input[type="text"]:focus, textarea:focus, select:focus {
      outline: none;
      border-color: var(--border-focus);
      box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.2);
    }
    textarea {
      resize: vertical;
      min-height: 70px;
      line-height: 1.4;
    }

    /* Quick Helper Pills */
    .quick-bar {
      display: flex;
      flex-wrap: wrap;
      gap: 0.35rem;
      margin-top: 0.15rem;
    }
    .pill-btn {
      background: var(--bg-input);
      border: 1px solid var(--border-subtle);
      color: var(--text-secondary);
      font-size: 0.67rem;
      padding: 0.2rem 0.5rem;
      border-radius: 4px;
      cursor: pointer;
      transition: all 0.12s ease;
    }
    .pill-btn:hover {
      background: var(--bg-card-hover);
      color: var(--text-primary);
      border-color: var(--border-focus);
    }
    .pill-btn.active {
      background: rgba(59, 130, 246, 0.18);
      border-color: var(--accent-blue);
      color: #bfdbfe;
      font-weight: 600;
    }

    /* Aperture Wheel / Dial */
    .dial-group {
      display: grid;
      grid-template-columns: repeat(8, 1fr);
      gap: 0.25rem;
    }
    .dial-btn {
      background: var(--bg-input);
      border: 1px solid var(--border-subtle);
      color: var(--text-secondary);
      font-family: var(--font-mono);
      font-size: 0.72rem;
      padding: 0.45rem 0;
      border-radius: 4px;
      cursor: pointer;
      text-align: center;
      transition: all 0.12s ease;
      position: relative;
    }
    .dial-btn:hover {
      border-color: var(--accent-blue);
      color: var(--text-primary);
    }
    .dial-btn.active {
      background: var(--accent-blue);
      border-color: var(--accent-blue);
      color: #ffffff;
      font-weight: 700;
      box-shadow: 0 0 10px rgba(59, 130, 246, 0.4);
    }
    .dial-btn.sweet-spot::after {
      content: "MTF";
      position: absolute;
      top: -6px;
      left: 50%;
      transform: translateX(-50%);
      font-size: 0.5rem;
      background: var(--accent-amber);
      color: #000;
      padding: 0 3px;
      border-radius: 2px;
      font-weight: 800;
      line-height: 1.1;
    }

    /* Right Output Panel */
    .output-panel {
      padding: 1.5rem 2rem;
      display: flex;
      flex-direction: column;
      gap: 1.25rem;
      overflow-y: auto;
      max-height: calc(100vh - 120px);
    }

    /* Engine Tabs Bar */
    .tabs-bar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 1px solid var(--border-subtle);
      padding-bottom: 0.75rem;
      flex-wrap: wrap;
      gap: 0.75rem;
    }
    .tabs {
      display: flex;
      gap: 0.35rem;
      flex-wrap: wrap;
    }
    .tab {
      background: transparent;
      border: 1px solid transparent;
      color: var(--text-secondary);
      font-size: 0.78rem;
      font-weight: 600;
      padding: 0.45rem 0.85rem;
      border-radius: 6px;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .tab:hover {
      color: var(--text-primary);
      background: var(--bg-card);
    }
    .tab.active {
      background: var(--bg-card);
      border-color: var(--border-subtle);
      color: var(--accent-cyan);
      box-shadow: 0 2px 8px rgba(0,0,0,0.4);
    }
    .action-btn {
      background: linear-gradient(135deg, var(--accent-blue), #2563eb);
      border: none;
      color: #ffffff;
      font-size: 0.78rem;
      font-weight: 600;
      padding: 0.5rem 1.15rem;
      border-radius: 6px;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 0.45rem;
      transition: all 0.15s ease;
      box-shadow: 0 2px 10px rgba(37, 99, 235, 0.3);
    }
    .action-btn:hover {
      background: #1d4ed8;
      transform: translateY(-1px);
    }
    .action-btn-secondary {
      background: var(--bg-canvas);
      border: 1px solid var(--border-subtle);
      color: var(--text-secondary);
      font-size: 0.72rem;
      font-family: var(--font-mono);
      font-weight: 600;
      padding: 0.42rem 0.85rem;
      border-radius: 6px;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 0.4rem;
      transition: all 0.15s ease;
    }
    .action-btn-secondary:hover {
      background: rgba(255, 255, 255, 0.08);
      color: #ffffff;
      border-color: #4a5568;
    }
    .action-btn-shield {
      background: rgba(244, 63, 94, 0.08);
      border: 1px solid rgba(244, 63, 94, 0.25);
      color: var(--accent-rose);
      font-size: 0.72rem;
      font-family: var(--font-mono);
      font-weight: 600;
      padding: 0.42rem 0.85rem;
      border-radius: 6px;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 0.4rem;
      transition: all 0.15s ease;
    }
    .action-btn-shield:hover {
      background: rgba(244, 63, 94, 0.18);
      color: #fecdd3;
      border-color: rgba(244, 63, 94, 0.5);
    }

    /* Reference Image & Anti-Drift Studio */
    .ref-dropzone {
      border: 2px dashed #2d3748;
      background: rgba(15, 23, 42, 0.4);
      border-radius: 8px;
      padding: 1.1rem;
      text-align: center;
      cursor: pointer;
      transition: all 0.2s ease;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
    }
    .ref-dropzone:hover, .ref-dropzone.dragover {
      border-color: var(--accent-cyan);
      background: rgba(56, 189, 248, 0.05);
      box-shadow: 0 0 15px rgba(56, 189, 248, 0.15);
    }
    .btn-ref-action {
      background: rgba(56, 189, 248, 0.12);
      border: 1px solid rgba(56, 189, 248, 0.3);
      color: var(--accent-cyan);
      font-size: 0.7rem;
      font-family: var(--font-mono);
      font-weight: 600;
      padding: 0.25rem 0.6rem;
      border-radius: 4px;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .btn-ref-action:hover {
      background: var(--accent-cyan);
      color: #000;
    }
    .btn-ref-danger {
      background: rgba(244, 63, 94, 0.12);
      border-color: rgba(244, 63, 94, 0.3);
      color: var(--accent-rose);
    }
    .btn-ref-danger:hover {
      background: var(--accent-rose);
      color: #000;
    }
    .mode-card {
      background: var(--bg-canvas);
      border: 1px solid var(--border-subtle);
      border-radius: 6px;
      padding: 0.75rem;
      text-align: left;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .mode-card:hover {
      border-color: #3e4c63;
      background: rgba(255, 255, 255, 0.02);
    }
    .mode-card.active {
      border-color: var(--accent-cyan);
      background: rgba(56, 189, 248, 0.08);
      box-shadow: 0 0 12px rgba(56, 189, 248, 0.15);
    }
    .check-item {
      display: flex;
      align-items: center;
      gap: 0.4rem;
      font-size: 0.72rem;
      color: var(--text-secondary);
      cursor: pointer;
      user-select: none;
    }
    .check-item input[type="checkbox"] {
      accent-color: var(--accent-cyan);
      cursor: pointer;
    }

    /* Payload Cards */
    .card {
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
      border-radius: 8px;
      padding: 1.25rem;
      display: flex;
      flex-direction: column;
      gap: 0.65rem;
    }
    .card-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .card-title {
      font-size: 0.72rem;
      font-family: var(--font-mono);
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--text-secondary);
    }
    .prompt-content {
      font-family: var(--font-mono);
      font-size: 0.82rem;
      background: var(--bg-canvas);
      border: 1px solid var(--border-subtle);
      border-radius: 6px;
      padding: 1rem;
      color: #e2e8f0;
      line-height: 1.6;
      white-space: pre-wrap;
      word-break: break-word;
      user-select: all;
    }

    .shield-content {
      font-family: var(--font-mono);
      font-size: 0.75rem;
      background: var(--bg-canvas);
      border: 1px solid rgba(244, 63, 94, 0.2);
      border-radius: 6px;
      padding: 0.85rem;
      color: #fda4af;
      line-height: 1.5;
    }

    /* Specs Grid */
    .specs-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 0.6rem;
    }
    .spec-item {
      background: var(--bg-canvas);
      border: 1px solid var(--border-subtle);
      border-radius: 6px;
      padding: 0.7rem;
      display: flex;
      flex-direction: column;
      gap: 0.15rem;
    }
    .spec-label {
      font-size: 0.65rem;
      color: var(--text-muted);
      font-family: var(--font-mono);
      text-transform: uppercase;
    }
    .spec-value {
      font-size: 0.78rem;
      color: var(--text-primary);
      font-weight: 600;
    }

    /* Toast Notification */
    .toast {
      position: fixed;
      bottom: 2rem;
      right: 2rem;
      background: var(--accent-green);
      color: #000;
      padding: 0.75rem 1.25rem;
      border-radius: 6px;
      font-weight: 700;
      font-size: 0.85rem;
      box-shadow: 0 10px 25px rgba(0, 0, 0, 0.5);
      transform: translateY(100px);
      opacity: 0;
      transition: all 0.25s cubic-bezier(0.16, 1, 0.3, 1);
      z-index: 999;
    }
    .toast.show {
      transform: translateY(0);
      opacity: 1;
    }

    /* 102MP Upscaler Modal & Trigger */
    .header-actions {
      display: flex;
      align-items: center;
      gap: 0.85rem;
    }
    .btn-upscaler-trigger {
      display: inline-flex;
      align-items: center;
      gap: 0.45rem;
      background: linear-gradient(135deg, rgba(6, 182, 212, 0.15), rgba(59, 130, 246, 0.15));
      border: 1px solid rgba(6, 182, 212, 0.4);
      color: var(--accent-cyan);
      font-size: 0.72rem;
      font-family: var(--font-mono);
      font-weight: 600;
      padding: 0.32rem 0.85rem;
      border-radius: 9999px;
      cursor: pointer;
      transition: all 0.2s ease;
    }
    .btn-upscaler-trigger:hover {
      background: linear-gradient(135deg, var(--accent-cyan), var(--accent-blue));
      color: #000;
      box-shadow: 0 0 15px rgba(6, 182, 212, 0.4);
    }
    .btn-photonqc-trigger {
      display: inline-flex;
      align-items: center;
      gap: 0.45rem;
      background: linear-gradient(135deg, rgba(99, 102, 241, 0.25), rgba(6, 182, 212, 0.25));
      border: 1px solid rgba(139, 92, 246, 0.65);
      color: #e0e7ff;
      font-size: 0.72rem;
      font-family: var(--font-mono);
      font-weight: 700;
      padding: 0.34rem 0.95rem;
      border-radius: 9999px;
      cursor: pointer;
      transition: all 0.2s ease;
      box-shadow: 0 0 12px rgba(99, 102, 241, 0.28);
    }
    .btn-photonqc-trigger:hover {
      background: linear-gradient(135deg, #6366f1, #06b6d4);
      color: #ffffff;
      box-shadow: 0 0 18px rgba(6, 182, 212, 0.55);
      transform: translateY(-1px);
    }
    .pqc-tabs {
      display: flex;
      gap: 0.4rem;
      border-bottom: 1px solid var(--border-subtle);
      padding-bottom: 0.65rem;
      flex-wrap: wrap;
    }
    .pqc-tab {
      background: rgba(255, 255, 255, 0.03);
      border: 1px solid var(--border-subtle);
      color: var(--text-secondary);
      font-size: 0.72rem;
      font-family: var(--font-mono);
      font-weight: 600;
      padding: 0.42rem 0.8rem;
      border-radius: 6px;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .pqc-tab:hover {
      border-color: var(--accent-cyan);
      color: #fff;
    }
    .pqc-tab.active {
      background: linear-gradient(135deg, rgba(99, 102, 241, 0.25), rgba(6, 182, 212, 0.22));
      border-color: var(--accent-cyan);
      color: var(--accent-cyan);
      box-shadow: 0 0 10px rgba(6, 182, 212, 0.2);
    }
    .modal-overlay {
      position: fixed;
      inset: 0;
      background: rgba(0, 0, 0, 0.82);
      backdrop-filter: blur(8px);
      display: none;
      align-items: center;
      justify-content: center;
      z-index: 1000;
      padding: 1.5rem;
    }
    .modal-overlay.active {
      display: flex;
    }
    .modal-content {
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
      border-radius: 12px;
      width: 100%;
      max-width: 960px;
      max-height: 90vh;
      overflow-y: auto;
      box-shadow: 0 25px 60px rgba(0, 0, 0, 0.85);
      display: flex;
      flex-direction: column;
    }
    .modal-header {
      padding: 1.1rem 1.6rem;
      border-bottom: 1px solid var(--border-subtle);
      display: flex;
      justify-content: space-between;
      align-items: center;
      background: #0b0e14;
    }
    .modal-body {
      padding: 1.6rem;
      display: flex;
      flex-direction: column;
      gap: 1.25rem;
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="brand-logo">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="12" cy="12" r="9"></circle><path d="M12 3v18M3 12h18"></path></svg>
      </div>
      <div>
        <div class="brand-title">
          <span>Optical Camera Compiler</span>
          <span class="brand-tag">v3.9.4 // PHOTONQC AI ENGINEERING PLATFORM</span>
        </div>
        <div class="brand-subtitle">Hardware-Level Optics, Sensor Physics, Anti-Drift Neural SR &amp; Print Calibration</div>
      </div>
    </div>
    <div class="header-actions">
      <button class="btn-photonqc-trigger" id="btnPhotonQCLab" onclick="openPhotonQCModal()" title="Open PhotonQC AI Photography Engineering Platform (Neural SR, Print ICC, Perceptual Evaluation &amp; Benchmark)">
        <span>⚡ PhotonQC Engineering Lab</span>
      </button>
      <button class="btn-upscaler-trigger" onclick="openUpscalerModal()" title="Open PIL Conservative 102MP Restoration and Upscale Lock">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line><line x1="11" y1="8" x2="11" y2="14"></line><line x1="8" y1="11" x2="14" y2="11"></line></svg>
        <span>102MP Upscaler Lock</span>
      </button>
      <div class="status-badge">
        <div class="pulse-dot"></div>
        <span id="rigStatusReadout">10 HARDWARE RIGS ACTIVE</span>
      </div>
    </div>
  </header>

  <!-- CALIBRATED SCENARIOS & RIGS: ORGANIZED BY CAMERA STYLE & AMBIENT STYLE -->
  <div class="scenario-bar">
    <div class="scenario-controls-container">
      
      <!-- 0. YOUR PROMPT: AI RIG ADVISOR -->
      <div class="scenario-prompt-advisor-group">
        <label class="scenario-label" for="scenarioPromptInput">
          <span>✨ Your Prompt:</span>
          <span class="advisor-tag">AI RIG ADVISOR</span>
        </label>
        <div class="advisor-input-wrap">
          <input type="text" id="scenarioPromptInput" class="scenario-prompt-input" 
                 placeholder="Type your scene (e.g. Master watchmaker in sunlit workshop)..." 
                 oninput="onScenarioPromptInput(this.value)"
                 onkeydown="if(event.key==='Enter') onScenarioPromptEnter()">
          <button type="button" class="btn-advisor-compile" id="btnCompileFromAdvisor" onclick="onScenarioPromptCompile()" title="Compile prompt immediately">
            <span>⚡ Compile Prompt</span>
          </button>
          <button type="button" class="btn-advisor-action" id="btnRunAdvisor" onclick="runRigAdvisor()" title="Analyze prompt & recommend top 3 optical packages">
            <span id="btnAdvisorText">✨ Recommend Rigs</span>
          </button>
        </div>
      </div>

      <!-- 1. CAMERA & LENS RIG STYLE DROPDOWN -->
      <div class="scenario-select-group">
        <label class="scenario-label" for="cameraPresetSelect">
          <span>📷 Camera Style:</span>
        </label>
        <select class="scenario-select" id="cameraPresetSelect" onchange="onCameraPresetSelectChange()">
          <option value="none" selected>✨ -- Clear / Build Your Own (Custom Rig) --</option>
          
          <optgroup label="👑 Medium Format Tri-Signatures (Verified Master Suites)">
            <option value="cam_module_a_phase_one_110mm">Module A: Phase One IQ4 151MP // Schneider 110mm LS f/2.8 (Resolving Authority)</option>
            <option value="cam_module_b_hasselblad_90v">Module B: Hasselblad X2D II 100MP // XCD 90mm f/2.5 V (HNCS HDR Tonal Realism)</option>
            <option value="cam_module_c_fujifilm_110mm">Module C: Fujifilm GFX100 II 102MP // Fujinon GF 110mm f/2 (Portrait Precision)</option>
          </optgroup>

          <optgroup label="🏆 Medium Format Commercial Titans (100MP–150MP)">
            <option value="cam_phase_one_iq4_still">Phase One XF IQ4 150MP // Schneider 80mm LS (Museum Fine Art Curator)</option>
            <option value="cam_phase_one_iq4_arch">Phase One XF IQ4 150MP // Schneider 55mm LS (Brutalist Concrete Library)</option>
            <option value="cam_hasselblad_h6d_para">Hasselblad H6D-100c // HC 100mm f/2.2 (Haute Couture Studio & Para 220)</option>
            <option value="cam_hasselblad_x2d_hncs">Hasselblad X2D II 100C // XCD 90mm f/2.5 V (HNCS 16-Bit Equestrian Editorial)</option>
            <option value="cam_fujifilm_gfx100ii_reala">Fujifilm GFX 100 II // GF 110mm f/2 (Carrara Marble Sculptor Atelier)</option>
            <option value="cam_fujifilm_gfx100ii_ts">Fujifilm GFX 100 II // GF 30mm f/5.6 T/S (Zero-Keystone Architectural Interior)</option>
            <option value="cam_fujifilm_gfx100rf_street">FUJIFILM GFX100RF // 35mm f/4 @ f/5.6 (Fixed 102MP Archival Street)</option>
          </optgroup>

          <optgroup label="🇩🇪 Leica Rangefinders & Precision Optics">
            <option value="cam_leica_m11_reportage">Leica M11 60MP // Summilux-M 35mm f/1.4 FLE II (Haussmannian Street Reportage)</option>
            <option value="cam_leica_m11_noctilux">Leica M11 60MP // Noctilux-M 50mm f/0.95 (Jazz Club The King of Light)</option>
            <option value="cam_leica_m6_analog_trix">Leica M6 Classic 35mm // Summicron-M 50mm f/2 (Kodak Tri-X 400 Street)</option>
            <option value="cam_leica_m6_cinestill_800t">Leica M6 // Summilux-M 35mm f/1.4 @ CineStill 800T (Tungsten Neon Halation Night)</option>
            <option value="cam_leica_q3_43_monochrom">Leica Q3 43 Monochrom 60.3MP // APO-Summicron 43mm f/2 ASPH (Filterless Low-Light)</option>
            <option value="cam_leica_q3_monochrom">Leica Q3 Monochrom 60.3MP // Summilux 28mm f/1.7 ASPH (Zero-CFA Archival)</option>
            <option value="cam_leica_sl2_motion_blur">Leica SL2 47.3MP // Summilux-SL 50mm f/1.4 @ f/2.8 (Stationary Subject vs Motion Trails)</option>
            <option value="cam_leica_sl3_p_apo">Leica SL3-P 44MP // APO-Summicron-SL 50mm f/2 (Foreign Dispatch Reportage)</option>
            <option value="cam_leica_sl3_p_apo_90mm">Leica SL3-P 45MP // APO-Summicron-SL 90mm f/2 ASPH (Architect Cantilever)</option>
            <option value="cam_leica_m11_summicron_apo_50mm">Leica M11 60MP // APO-Summicron-M 50mm f/2 ASPH (Watchmaker Atelier Micro-Contrast)</option>
            <option value="cam_leica_m11_noctilux_75mm">Leica M11 60MP // Noctilux-M 75mm f/1.25 ASPH (Cellist Velvet Bokeh Intermission)</option>
            <option value="cam_leica_m11_summicron_90mm">Leica M11 60MP // APO-Summicron-M 90mm f/2 ASPH (Rain-Slicked Boulevard Flaneur)</option>
            <option value="cam_leica_m11_summilux_35mm_asph_ii">Leica M11 60MP // Summilux-M 35mm f/1.4 ASPH II (Latin Quarter Photojournalist)</option>
            <option value="cam_leica_ma_hammertone_film">Leica M-A Hammertone (£5,700) // Summilux-M 50mm f/1.4 Silver Chrome (1960s M-D Heritage Analog)</option>
            <option value="cam_leica_m11p_hammertone_digital">Leica M11-P Hammertone (£8,500) // APO-Summicron-M 50mm f/2 (60MP Triple-Res Rangefinder)</option>
          </optgroup>

          <optgroup label="🦅 Wildlife & Extreme Telephoto Systems">
            <option value="cam_nikon_z9_tele_wildlife">Nikon Z 9 // NIKKOR Z 600mm f/4 TC VR S @ 840mm (Super-Telephoto Wildlife Compression)</option>
            <option value="cam_nikon_z9_plena">Nikon Z 9 45.7MP // NIKKOR Z 135mm f/1.8 S Plena (Plena Circular Bokeh Cellist)</option>
          </optgroup>

          <optgroup label="🎬 Hollywood Cinema & 65mm Motion Picture">
            <option value="cam_imax_msm_9802_bw">IMAX MSM 9802 15-perf 65mm // Kodak Double-X 5222 (Monumental B&W Close-Up)</option>
            <option value="cam_arri_alexa_265_vista">ARRI ALEXA 265 // 65mm Format Sensor (Large-Format Digital Vista)</option>
            <option value="cam_arri_alexa_35_cooke">ARRI Alexa 35 ALEV 4 // Cooke S4/i 50mm T2.0 (The Cooke Look Speakeasy)</option>
            <option value="cam_arri_alexa_35_anamorphic">ARRI Alexa 35 Scope // Atlas Orion 65mm 2.0x (Cyan Streak Flare & Oval Bokeh)</option>
            <option value="cam_sony_fx_venice_noir">Sony VENICE 2 // FE 50mm f/1.2 GM @ f/2.8 (Venice S-Cinetone Saxophone Noir)</option>
            <option value="cam_sony_fx5_open_gate">Sony FX5 (ILME-FX5) // 5K 3:2 Open Gate 16-bit X-OCN (Netflix Approved)</option>
            <option value="cam_sony_fx3_lowlight">Sony FX3 (ILME-FX3) // Dual Base ISO 12800 Low-Light Full-Frame</option>
            <option value="cam_sony_fx6_docu_nd">Sony FX6 (ILME-FX6) // Electronic Variable ND Daylight Full-Frame</option>
            <option value="cam_sony_fx9_6k_oversample">Sony FX9 (PXW-FX9) // 6K Oversampled Full-Frame Cinema ENG</option>
            <option value="cam_sony_burano_pl_ibis">Sony BURANO // 8.6K 16-bit X-OCN PL-Mount IBIS Cinema</option>
            <option value="cam_sony_venice_6k_anamorphic">Sony VENICE (MPC-3610) // 6K Open Gate 1.8x Anamorphic Cinema</option>
            <option value="cam_sony_fx30_s35_cinema">Sony FX30 (ILME-FX30) // Sigma 18-50mm f/2.8 DC DN (Super 35 / APS-C Dual Base ISO)</option>
            <option value="cam_canon_r5c_8k_hybrid">Canon EOS R5 C // RF 28-70mm f/2.8 IS STM (45MP Stills &amp; 8K Cinema RF Hybrid)</option>
            <option value="cam_canon_c80_cinema">Canon EOS C80 // RF 24-70mm F2.8L (BSI Stacked Triple Base ISO RF Cinema)</option>
          </optgroup>

          <optgroup label="🎞️ Analog Sheet Film, Large & Medium Formats">
            <option value="cam_nikon_fm2_kodachrome">Nikon FM2 // Nikkor 105mm f/2.5 AI-S @ Kodachrome 64 (Available-Light Reportage Portrait)</option>
            <option value="cam_contax_645_wedding">Contax 645 // Zeiss Planar 80mm f/2 @ Fuji Pro 400H +1 (High-Key Fine Art Wedding)</option>
            <option value="cam_hasselblad_xpan_panorama">Hasselblad XPan // 45mm f/4 @ 24x65mm (2.7:1 Panoramic Landscape)</option>
            <option value="cam_deardorff_8x10_portrait">Deardorff 8x10 // Schneider Symmar-S 360mm @ Tri-X (White Seamless Open-Shade Portrait)</option>
            <option value="cam_antique_view_8x10_collodion">8x10 Antique View Camera // Uncoated Brass Lens @ Wet-Plate Collodion (Southern Gothic Plate)</option>
            <option value="cam_linhof_4x5_architectural">Linhof Master Technika 4x5 // Schneider 150mm f/5.6 (Neoclassical Rotunda)</option>
            <option value="cam_linhof_4x5_desert">Linhof Master Technika 4x5 // Rodenstock 90mm f/4.5 (Expansive Desert Strata)</option>
            <option value="cam_pentax_67_bokeh_king">Pentax 67 II 6x7 // SMC 105mm f/2.4 (The Bokeh King Dune Ocean Portrait)</option>
            <option value="cam_pentax_67_cotswolds">Pentax 67 II 6x7 // SMC 90mm f/2.8 (Cotswolds English Country Garden)</option>
            <option value="cam_hasselblad_500cm_zeiss">Hasselblad 500C/M 6x6 // Zeiss Planar 80mm f/2.8 CF (Tuscan Chianti Vineyard)</option>
          </optgroup>

          <optgroup label="📸 Iconic Compacts & Street Documentary">
            <option value="cam_contax_t2_candid">Contax T2 // Zeiss Sonnar 38mm f/2.8 T* (Direct-Flash Night Candid)</option>
            <option value="cam_ricoh_gr_iv_street">Ricoh GR IV // GR 18.3mm f/2.8 (28mm Snap Street)</option>
            <option value="cam_canon_g7x_iii_flash">Canon G7 X Mark III // 24-100mm f/1.8-2.8 @ 24mm f/4.0 (Direct Flash Tokyo Izakaya Snapshot)</option>
            <option value="cam_fujifilm_xe5_reala_street">Fujifilm X-E5 40.2MP // XF 27mm f/2.8 R WR @ f/5.6 (Best Travel Camera Overall // Reala Ace Kyoto Street)</option>
            <option value="cam_sony_a7c_ii_cinetone">Sony Alpha 7C II 33MP // FE 40mm F2.5 G @ f/2.8 (S-Cinetone Milan Street Style)</option>
            <option value="cam_nikon_z50_ii_street">Nikon Z50 II 20.9MP // NIKKOR Z DX 24mm f/1.7 @ f/2.8 (Picture Control Ceramicist Workshop)</option>
            <option value="cam_sony_a6700_sigma1850">Sony Alpha 6700 26.0MP // Sigma 18-50mm f/2.8 DC DN | C (APS-C AI Recognition Hybrid)</option>
            <option value="cam_canon_r7_apsc">Canon EOS R7 32.5MP // Sigma 18-50mm f/2.8 DC DN (RF) (Flagship APS-C 8-Stop IBIS)</option>
            <option value="cam_nikon_zf_heritage">Nikon Z f 24.5MP // NIKKOR Z 40mm f/2 SE (Heritage Brass-Dial Full-Frame Mirrorless)</option>
            <option value="cam_om_system_om3_fomapan400">OM System OM-3 20.4MP // M.Zuiko 17mm f/1.8 II (Creative Dial Mono — Fomapan 400 Aesthetic)</option>
          </optgroup>

          <optgroup label="🌲 Weather-Sealed Adventure & Hybrid Documentary">
            <option value="cam_om_system_om5_ii_wild">OM System OM-5 Mark II // M.Zuiko 12-40mm f/2.8 PRO II @ f/4.0 (IP53 Rainforest Mist Expedition)</option>
            <option value="cam_lumix_g97_hybrid_doc">Panasonic Lumix G97 // Leica DG 12-60mm f/2.8-4.0 @ f/4.0 (V-Log L Florentine Leather Artisan)</option>
          </optgroup>

          <optgroup label="🚁 Aerial & Nadir Geometry">
            <option value="cam_dji_mavic_4_pro_nadir">DJI Mavic 4 Pro // Hasselblad 4/3 28mm-equiv (Nadir Aerial Geometry)</option>
          </optgroup>

          <optgroup label="🔬 Skin, Eyes & Hyperreal Portrait Masters">
            <option value="cam_phase_one_iq4_macro_beauty">Phase One XF IQ4 150MP // Schneider 120mm LS f/4 Macro @ f/16 (1:1 Beauty Macro, Lips & Lashes)</option>
            <option value="cam_canon_eos_r5_ii_macro_iris">Canon EOS R5 Mark II // RF 100mm f/2.8L Macro @ 1.4x f/16 Focus-Stacked (Iris & Lash Macro)</option>
            <option value="cam_mamiya_rz67_kino_flo">Mamiya RZ67 // 140mm f/4.5 Macro @ Portra 800, Twin Kino Flo Banks (Close-Up Character Portrait)</option>
            <option value="cam_polaroid_20x24_contact">Polaroid 20x24 // Polacolor @ Life-Size (Monumental Contact-Scale Portrait)</option>
            <option value="cam_canon_eos_r5_ii_vogue_soft">Canon EOS R5 Mark II 45MP // RF 85mm f/1.2L @ f/1.4 (Vogue Sculptural Soft Beauty)</option>
            <option value="cam_canon_eos_r5_ii_vogue_texture">Canon EOS R5 Mark II 45MP // RF 85mm f/1.2L @ f/8 (Vogue Deep Skin Texture Editorial)</option>
          </optgroup>

          <optgroup label="⚡ Flagship Stacked & High-Resolution Systems">
            <option value="cam_sony_a7r_vi_66mp_portrait">Sony Alpha 7R VI 66.8MP (ILCE-7RM6) // FE 85mm F1.4 GM II (66.8MP Stacked Exmor RS & BIONZ XR2 Portrait)</option>
            <option value="cam_sony_a7r_vi_pixel_shift_arch">Sony Alpha 7R VI 66.8MP (ILCE-7RM6) // FE 28-70mm F2 GM (16-Stop DR & 16-Shot Pixel Shift Archival)</option>
            <option value="cam_sony_a1_ii_flash_freeze">Sony a1 II 50.1MP // FE 85mm f/1.4 GM II (1/400s Flash Freeze Fencing)</option>
            <option value="cam_sony_a7rv_macro_horology">Sony Alpha 7R V 61MP // FE 90mm f/2.8 Macro G OSS (Horologist Macro Micro-Bench)</option>
            <option value="cam_sony_a7rv_depixel_flat">Sony Alpha 7R V 61MP // 55mm f/1.8 ZA (Flat Copy-Stand & De-Pixelate v2.0 OCR)</option>
            <option value="cam_canon_eos_r1_action">Canon EOS R1 Full-Frame // RF 70-200mm f/2.8L (Decisive Ballet Grand Jeté)</option>
            <option value="cam_canon_eos_r6_iii_allrounder">Canon EOS R6 Mark III 32.5MP // RF 24-70mm f/2.8L (All-Rounder Architect Studio)</option>
            <option value="cam_nikon_z5_ii_allrounder">Nikon Z 5 II 24MP // NIKKOR Z 24-70mm f/4 S (All-Rounder Documentary Craft)</option>
            <option value="cam_panasonic_s1rii_micro">Panasonic LUMIX S1R II // Lumix S 100mm f/2.8 Macro (1:1 Orchid Micro-Science)</option>
            <option value="cam_sony_a9_iii_global">Sony Alpha 9 III 24.6MP // FE 50mm F1.2 GM (Global Shutter 1/80,000s Sync Flagship)</option>
            <option value="cam_sony_a7_v_hybrid">Sony Alpha 7 V 33.0MP // Sigma 28-70mm f/2.8 DG DN (Partially-Stacked BIONZ XR2 Hybrid)</option>
            <option value="cam_sony_a7cr_travel61mp">Sony Alpha 7CR 61.0MP // Sigma 85mm f/1.4 DG DN Art (Compact High-Res Full-Frame)</option>
            <option value="cam_canon_r3_flagship">Canon EOS R3 24.1MP // RF 85mm F1.2L USM (Stacked Integrated-Grip Eye Control AF)</option>
            <option value="cam_nikon_z8_flagship">Nikon Z 8 45.7MP // NIKKOR Z 24-70mm f/2.8 S II (Stacked EXPEED 7 ISO 64 Flagship)</option>
            <option value="cam_nikon_z6iii_hybrid">Nikon Z 6 III 24.5MP // NIKKOR Z 24-120mm f/4 S (Partially-Stacked 8-Stop Focus-Point VR)</option>
          </optgroup>

          <optgroup label="🔭 DSLR Hall of Fame (Best DSLRs Overall & Category Leaders)">
            <option value="cam_nikon_d850_portrait_master">Nikon D850 45.7MP FX BSI // AF-S 105mm f/1.4E ED (Best DSLR Overall — 3D Hi-Fi Portrait)</option>
            <option value="cam_nikon_d850_landscape_iso64">Nikon D850 45.7MP FX BSI // AF-S 14-24mm f/2.8G @ ISO 64 (14.8 EV Dynamic Range Landscape)</option>
            <option value="cam_nikon_d500_action_wildlife">Nikon D500 20.9MP DX // AF-S 500mm f/5.6E PF VR (Best DSLR for Sports & Action)</option>
            <option value="cam_pentax_k1_ii_pixel_shift">Pentax K-1 Mark II 36.4MP // HD D FA* 50mm f/1.4 AW (Best Value Full-Frame DSLR — Pixel Shift II)</option>
            <option value="cam_nikon_d780_enthusiast">Nikon D780 24.5MP FX BSI // AF-S 24-120mm f/4G VR (Best Full-Frame DSLR for Enthusiasts)</option>
            <option value="cam_canon_eos_5d_iv_pro">Canon EOS 5D Mark IV 30.4MP // EF 85mm f/1.4L IS USM (Best Professional DSLR)</option>
            <option value="cam_canon_eos_5d_iii_classic">Canon EOS 5D Mark III 22.3MP // EF 50mm f/1.2L USM (Best Value Classic Full-Frame DSLR)</option>
            <option value="cam_canon_eos_90d_enthusiast">Canon EOS 90D 32.5MP // EF-S 17-55mm f/2.8 IS USM (Best DSLR for Enthusiasts)</option>
            <option value="cam_canon_eos_850d_travel">Canon EOS 850D / Rebel T8i 24.1MP // EF-S 18-135mm IS USM (Best DSLR for Travel)</option>
            <option value="cam_canon_eos_250d_lightweight">Canon EOS 250D / Rebel SL3 24.1MP // EF 50mm f/1.8 STM (Best Lightweight DSLR)</option>
            <option value="cam_nikon_d3500_beginner">Nikon D3500 24.2MP DX // AF-S DX 35mm f/1.8G (Best Beginner DSLR)</option>
          </optgroup>
        </select>
      </div>

      <!-- 2. AMBIENT & LIGHTING STYLE DROPDOWN -->
      <div class="scenario-select-group">
        <label class="scenario-label" for="ambientPresetSelect">
          <span>🌤️ Ambient Style:</span>
        </label>
        <select class="scenario-select" id="ambientPresetSelect" onchange="onAmbientPresetSelectChange()">
          <option value="none" selected>✨ -- Clear / Build Your Own (Custom Ambience) --</option>
          
          <optgroup label="🏙️ Cities & Urban Streetscapes">
            <option value="amb_paris_haussmann">Paris Saint-Germain // Haussmann Limestone, Zinc Roofs & Overcast Diffuse (5500K)</option>
            <option value="amb_tokyo_shinjuku">Tokyo Shinjuku Alleyway // Wet Reflective Asphalt, Glowing Neon & Puddles</option>
            <option value="amb_nyc_soho_loft">New York SoHo Cast-Iron // Raking Morning Sunbeam, Fire Escapes & Cobblestone</option>
            <option value="amb_london_mayfair">London Mayfair Mews // Portland Limestone, Black Railings & Soft Misty Drizzle</option>
            <option value="amb_milan_portico">Milan Brera Design Quarter // High-Contrast Italian Marble Portico Shadows</option>
            <option value="amb_kyoto_gion">Kyoto Gion Preservation Lane // Dark Aged Cedar, Glowing Lanterns & Rain</option>
            <option value="amb_berlin_concrete">Berlin Mitte Industrial Yard // Raw Board-Formed Concrete & Cold Overcast</option>
          </optgroup>

          <optgroup label="🏨 Luxury Hospitality & Architectural Sanctuaries">
            <option value="amb_amalfi_terrace">Amalfi Coast Cliffside Villa // Terracotta, Morning Sun & Mediterranean Sea Breeze</option>
            <option value="amb_manhattan_penthouse">Manhattan Skyline Penthouse // Floor-to-Ceiling Glass & Golden Sunrise Horizon</option>
            <option value="amb_paris_palace_lobby">Parisian Grand Palace Lobby // Fluted Carrara Marble & Crystal Chandeliers</option>
            <option value="amb_kyoto_ryokan">Kyoto Luxury Sukiya Ryokan // Tatami Mats, Sliding Shoji & Moss Garden Sunbeams</option>
            <option value="amb_alpine_chalet">Saint-Moritz Alpine Chalet // Raw Granite Fireplace, Cashmere & Mountain Snowlight</option>
            <option value="amb_speakeasy_lounge">Speakeasy Cocktail Lounge // Dim Filament Tungsten, Midnight Velvet & Mirrors</option>
          </optgroup>

          <optgroup label="🌊 Coastal, Maritime & Island Escapes">
            <option value="amb_mediterranean_cliff">Mediterranean White Cliffside // Sun-Bleached Rock, Bougainvillea & Azure Sea</option>
            <option value="amb_atlantic_dunes">Windswept Atlantic Ocean Dunes // Low Golden Hour Sun & Wild Dune Grass</option>
            <option value="amb_nordic_fjord">Norwegian Coastal Fjord // Cool Sea Mist, Dark Wet Granite & Mossy Rocks</option>
            <option value="amb_tropical_shore">Polynesian Secluded Shoreline // Coconut Palm Silhouettes & Humid Sunset Glow</option>
            <option value="amb_big_sur_bluffs">Big Sur California Coastline // High Coastal Bluffs, Pacific Marine Layer & Sun Break</option>
          </optgroup>

          <optgroup label="🌾 Terroir, Rural Landscapes & Wild Nature">
            <option value="amb_tuscan_vineyard">Tuscan Chianti Hills // Cypress Avenue, Warm Golden Dust & Terracotta Earth</option>
            <option value="amb_pnw_pine_forest">Pacific Northwest Pine Forest // Douglas Fir Canopy, Morning Mist & Damp Earth</option>
            <option value="amb_cotswolds_garden">Cotswolds English Cottage Garden // Blooming Climbing Roses & Gentle English Daylight</option>
            <option value="amb_mojave_desert">Mojave Desert Sandstone Plateau // Monumental Strata, Dune Shadows & Azure Sky</option>
            <option value="amb_highland_moor">Scottish Highlands Heather Moor // Low Raking Clouds, Peat Moss & Windblown Grass</option>
          </optgroup>

          <optgroup label="📸 High-End Commercial Studio & Exhibition">
            <option value="amb_cosmetic_packshot">Luxury Cosmetic Packshot // Diffused Strip Softboxes, Water Droplets & 100% SKU Gate</option>
            <option value="amb_haute_couture_studio">Haute Couture Runway Studio // Giant Broncolor Para 220 Strobe & Infinity Cove</option>
            <option value="amb_sculptor_atelier">Carrara Sculptor Atelier // Swirling Limestone Dust & High Raking Directional Sun</option>
            <option value="amb_horologist_bench">Horologist Micro-Bench // Macro Brass Gears & Focused Worklamp Illumination</option>
            <option value="amb_museum_rotunda">Neoclassical Museum Rotunda // Soaring Fluted Columns & Coffered Glass Skylight</option>
            <option value="amb_commercial_gobo_copy">Commercial Advertising Hero // Venetian Blinds Gobo Shadow & Left-Third Copy Space</option>
          </optgroup>

          <optgroup label="✨ Mastery Protocols & Technical Directives">
            <option value="amb_4d_liquid_glass">4D Liquid Glass & Latex High-Fashion // Contour Rim Strobe & Opaque Black Void</option>
            <option value="amb_heavyweight_morphology">Calibrated Heavyweight Body Morphology // Directional Window Rake & Skin Pores</option>
            <option value="amb_baryta_print_prepress">Exhibition Prepress Master // Baryta Fine Art 16x24@300 Print Calibration</option>
            <option value="amb_depixel_v2_restoration">Universal De-Pixelate v2.0 // Flat Copy-Stand & Character-for-Character OCR Safety</option>
            <option value="amb_monochrome_luminance">Pure Monochromatic Luminance // Zero-CFA Monochromatic Sensor & Obsidian Blacks</option>
          </optgroup>
        </select>
      </div>

      <!-- 3. CLEAR / BUILD YOUR OWN BUTTON -->
      <button class="btn-surprise" id="btnClearBuildOwn" onclick="clearToSurprise()" title="Reset all creative and technical fields to build your own scene freely">
        <span>↺ Clear / Build Your Own</span>
      </button>

      <!-- Legacy shim element -->
      <select id="scenarioSelect" style="display:none;"><option value="none">none</option></select>

    </div>
    <div class="scenario-hint">
      Pick a <strong>Camera Rig</strong> for hardware & optics, or an <strong>Ambient Style</strong> for lighting & atmosphere. Click <strong>Clear / Build Your Own</strong> to write freely.
    </div>

    <!-- TOP 3 RECOMMENDED RIGS DRAWER -->
    <div id="rigAdvisorContainer" class="rig-advisor-drawer" style="display: none;">
      <div class="advisor-drawer-header">
        <div class="advisor-drawer-title-row">
          <span class="advisor-drawer-icon">🎯</span>
          <span class="advisor-drawer-title">AI Rig Advisor — Top 3 Optical Packages</span>
          <span class="advisor-gate-badge" id="advisorGateBadge">✓ Anti-Drift &amp; Anti-Hallucination Certified</span>
        </div>
        <button type="button" class="btn-advisor-close" onclick="closeRigAdvisor()" title="Close recommendations">✕</button>
      </div>
      <div class="advisor-cards-container" id="advisorCardsContainer">
        <!-- Populated dynamically by JavaScript -->
      </div>
    </div>
  </div>

  <div class="container">
    <!-- LEFT PANEL: HARDWARE RIG & OPTICAL DIALS -->
    <div class="rig-panel">

      <!-- 1. CAMERA SYSTEM & SENSOR -->
      <div class="panel-section">
        <div class="section-header">
          <div class="section-title">01. Camera Body & Sensor Format</div>
          <div class="section-meta" id="sensorGateMeta">36x24mm Full-Frame</div>
        </div>
        <div class="field-group">
          <label for="profileSelect">Camera Body System</label>
          <select id="profileSelect" onchange="onProfileChange()">
            <!-- Populated dynamically via API -->
          </select>
        </div>
        <div class="field-group">
          <label for="lensSelect">Optics & Matched Glass</label>
          <select id="lensSelect" onchange="onLensSelectChange()">
            <!-- Populated based on camera system -->
          </select>
          <input type="text" id="customLensInput" placeholder="Or enter custom lens (e.g. 50mm f/1.2)..." style="margin-top: 0.35rem;" oninput="debounceCompile()">
        </div>
      </div>

      <!-- 2. SCENE & SUBJECT DIRECTION -->
      <div class="panel-section">
        <div class="section-header">
          <div class="section-title">02. Scene Creative Intent</div>
          <div class="section-meta">Subject, Setting & Mood</div>
        </div>

        <div class="field-group">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.35rem;">
            <label for="subjectInput" style="margin-bottom: 0;">Subject & Core Action <span class="hint">(Keep simple or detailed)</span></label>
            <button type="button" class="btn-advisor-compile" style="padding: 0.22rem 0.65rem; font-size: 0.7rem;" onclick="compile()" title="Compile prompt immediately">
              ⚡ Compile Prompt
            </button>
          </div>
          <textarea id="subjectInput" placeholder="e.g. Woman in tailored trench coat standing under an umbrella..." oninput="onSubjectInput(this.value)"></textarea>
        </div>

        <div class="field-group">
          <label>Framing & Crop</label>
          <input type="text" id="framingInput" placeholder="e.g. three-quarter editorial portrait" oninput="debounceCompile()">
          <div class="quick-bar">
            <button class="pill-btn" onclick="setFraming('extreme macro iris and skin detail portrait')">Macro</button>
            <button class="pill-btn" onclick="setFraming('tight head and shoulders portrait')">Headshot</button>
            <button class="pill-btn active" onclick="setFraming('three-quarter editorial portrait')">3/4 Editorial</button>
            <button class="pill-btn" onclick="setFraming('full-length architectural fashion portrait')">Full-Length</button>
            <button class="pill-btn" onclick="setFraming('wide environmental cinematic frame')">Wide Env</button>
          </div>
        </div>

        <!-- Quick Scene & Environment Builder Helpers -->
        <div class="field-group" style="margin-top: 0.2rem;">
          <label for="environmentInput">Environment & Location <span class="hint">Editable text</span></label>
          <input type="text" id="environmentInput" placeholder="e.g. wet cobblestone Paris street, limestone Haussmann facade" oninput="debounceCompile()">
          
          <!-- Environment category helper chips -->
          <div class="quick-bar" style="margin-top: 0.35rem;">
            <button class="pill-btn" onclick="injectEnv('city street')">City Street</button>
            <button class="pill-btn" onclick="injectEnv('luxury hotel')">Hotel</button>
            <button class="pill-btn" onclick="injectEnv('coastal beach')">Beach</button>
            <button class="pill-btn" onclick="injectEnv('rural vineyard')">Rural</button>
            <button class="pill-btn" onclick="injectEnv('photo studio')">Studio</button>
            <button class="pill-btn" onclick="injectEnv('architectural interior')">Architecture</button>
            <button class="pill-btn" onclick="injectEnv('pine forest')">Nature</button>
          </div>
        </div>

        <div class="field-row">
          <div class="field-group">
            <label for="timeWeatherSelect">Time of Day & Weather</label>
            <select id="timeWeatherSelect" onchange="onTimeWeatherChange()">
              <option value="auto">Natural Ambient / Scene Default</option>
              <option value="golden_hour">Golden Hour (Warm low-angle sun, long shadows)</option>
              <option value="blue_hour">Blue Hour Dusk (Cool twilight, ambient glow)</option>
              <option value="overcast" selected>Overcast Diffuse (Softbox sky, clean skin)</option>
              <option value="noon_sun">Midday Direct Sun (Crisp geometric shadows)</option>
              <option value="rainy_wet">Rainy & Wet (Reflective asphalt, damp mist)</option>
              <option value="morning_fog">Morning Fog (Shafts of light, deep atmosphere)</option>
              <option value="night_city">Night (Atmospheric streetlamps & neon glow)</option>
            </select>
          </div>
          <div class="field-group">
            <label for="moodInput">Mood / Emotion</label>
            <input type="text" id="moodInput" placeholder="e.g. effortless, contemplative, serene" oninput="debounceCompile()">
          </div>
        </div>

        <div class="field-row">
          <div class="field-group">
            <label for="countryCitySelect">Country / City <span class="hint">130+ Global Hubs</span></label>
            <select id="countryCitySelect" onchange="onCountryCityChange()">
              <option value="none">Universal / Anywhere (No Specific City)</option>
              <optgroup label="United States (18 Cities)">
                <option value="usa_nyc">New York City, USA (Manhattan, SoHo, Brownstones)</option>
                <option value="usa_la">Los Angeles, USA (Venice, DTLA Arts, Hollywood Hills)</option>
                <option value="usa_chicago">Chicago, USA (Loop Architecture, Riverwalk)</option>
                <option value="usa_sf">San Francisco, USA (Victorian Painted Ladies, Bay Fog)</option>
                <option value="usa_miami">Miami, USA (South Beach Art Deco, Biscayne Bay)</option>
                <option value="usa_seattle">Seattle, USA (Pike Place, Puget Sound Mist)</option>
                <option value="usa_boston">Boston, USA (Beacon Hill Red Brick, Cobblestones)</option>
                <option value="usa_austin">Austin, USA (South Congress, Texas Limestone)</option>
                <option value="usa_new_orleans">New Orleans, USA (French Quarter Wrought Iron)</option>
                <option value="usa_las_vegas">Las Vegas, USA (Strip Neon Glare, Mojave Horizon)</option>
                <option value="usa_nashville">Nashville, USA (Music Row Studios, Neon Marquee)</option>
                <option value="usa_philadelphia">Philadelphia, USA (Historic Brick Rowhomes, Rittenhouse)</option>
                <option value="usa_dc">Washington D.C., USA (Neoclassical Marble, Georgetown)</option>
                <option value="usa_denver">Denver, USA (LoDo Historic Lofts, Rocky Backdrop)</option>
                <option value="usa_portland">Portland, USA (Pearl District, Evergreen Mist)</option>
                <option value="usa_atlanta">Atlanta, USA (Midtown Tree Canopy, Modernist Lofts)</option>
                <option value="usa_honolulu">Honolulu, Hawaii, USA (Waikiki Coast, Volcanic Ridges)</option>
                <option value="usa_santa_fe">Santa Fe, New Mexico, USA (Pueblo Adobe, Earth Tones)</option>
              </optgroup>
              <optgroup label="Canada (11 Cities)">
                <option value="can_toronto">Toronto, Canada (Victorian Bay-and-Gables, Financial Core)</option>
                <option value="can_vancouver">Vancouver, Canada (Gastown Brick, Seawall, Mountains)</option>
                <option value="can_montreal">Montreal, Canada (Old Montreal Cobblestones, Greystone Facades)</option>
                <option value="can_quebec_city">Quebec City, Canada (Château Frontenac, Walled Old Quebec)</option>
                <option value="can_calgary">Calgary, Canada (Modern High-Rise Glass, Bow River)</option>
                <option value="can_ottawa">Ottawa, Canada (Gothic Revival Parliament, Rideau Canal)</option>
                <option value="can_victoria">Victoria, Canada (Inner Harbour Stone, British Colonial)</option>
                <option value="can_banff">Banff, Canada (Alpine Timber Lodges, Turquoise Glaciers)</option>
                <option value="can_halifax">Halifax, Canada (Maritime Wharves, Weathered Clapboard)</option>
                <option value="can_edmonton">Edmonton, Canada (River Valley Parkland, Strathcona Brick)</option>
                <option value="can_winnipeg">Winnipeg, Canada (Exchange District Terracotta Masonry)</option>
              </optgroup>
              <optgroup label="Brazil (12 Cities)">
                <option value="bra_rio">Rio de Janeiro, Brazil (Copacabana Wave, Sugarloaf, Tijuca)</option>
                <option value="bra_saopaulo">São Paulo, Brazil (Paulista Monoliths, Vila Madalena Art)</option>
                <option value="bra_salvador">Salvador da Bahia, Brazil (Pelourinho Pastel Baroque, Cobblestones)</option>
                <option value="bra_brasilia">Brasília, Brazil (Niemeyer White Curves, Monumental Axis)</option>
                <option value="bra_curitiba">Curitiba, Brazil (Botanical Glass Dome, Pine Avenues)</option>
                <option value="bra_florianopolis">Florianópolis, Brazil (Azorean Fishing Villages, Emerald Lagoons)</option>
                <option value="bra_belohorizonte">Belo Horizonte, Brazil (Pampulha Modernism, Iron Mountains)</option>
                <option value="bra_manaus">Manaus, Brazil (Teatro Amazonas Belle Époque, Rio Negro)</option>
                <option value="bra_recife">Recife, Brazil (Recife Antigo Dutch Colonial, Mangrove Bridges)</option>
                <option value="bra_paraty">Paraty, Brazil (UNESCO Whitewashed Walls, Irregular Cobblestones)</option>
                <option value="bra_ouro_preto">Ouro Preto, Brazil (Baroque Mountain Slopes, Soapstone Sculptures)</option>
                <option value="bra_fortaleza">Fortaleza, Brazil (Iracema Oceanfront, Jangada Coastal Sun)</option>
              </optgroup>
              <optgroup label="Europe (34 Cities)">
                <option value="eur_paris" selected>Paris, France (Haussmann Limestone, Zinc Mansards, Balconies)</option>
                <option value="eur_london">London, UK (Georgian Red Brick, Portland Stone, Thames Mist)</option>
                <option value="eur_milan">Milan, Italy (Duomo Marble Spires, Galleria Glass, Fashion District)</option>
                <option value="eur_rome">Rome, Italy (Ancient Travertine, Ochre Palazzi, Sunlit Piazzas)</option>
                <option value="eur_florence">Florence, Italy (Renaissance Sandstone, Arno Bridges, Terracotta)</option>
                <option value="eur_venice">Venice, Italy (Venetian Gothic Palazzi, Canal Reflections)</option>
                <option value="eur_berlin">Berlin, Germany (Bauhaus Minimalism, Raw Brick Lofts, Boulevards)</option>
                <option value="eur_amsterdam">Amsterdam, Netherlands (Gabled Canal Houses, Brick Bridges)</option>
                <option value="eur_barcelona">Barcelona, Spain (Modernisme Curves, Warm Catalan Stone)</option>
                <option value="eur_madrid">Madrid, Spain (Gran Vía Facades, Habsburg Plazas, Castilian Sun)</option>
                <option value="eur_lisbon">Lisbon, Portugal (Glazed Azulejo Tiles, Terracotta Miradouros)</option>
                <option value="eur_porto">Porto, Portugal (Ribeira River Granite, Blue Ceramic Cladding)</option>
                <option value="eur_vienna">Vienna, Austria (Imperial Ringstraße, Gilded Baroque, Marble Cafes)</option>
                <option value="eur_prague">Prague, Czech Republic (Gothic Spires, Charles Bridge, Bohemian Alleys)</option>
                <option value="eur_budapest">Budapest, Hungary (Art Nouveau Stone, Danube Riverfront Bridges)</option>
                <option value="eur_edinburgh">Edinburgh, Scotland (Old Town Volcanic Closes, New Town Sandstone)</option>
                <option value="eur_dublin">Dublin, Ireland (Georgian Painted Doors, Temple Bar Cobblestones)</option>
                <option value="eur_copenhagen">Copenhagen, Denmark (Nyhavn Townhouses, Minimalist Danish Brick)</option>
                <option value="eur_stockholm">Stockholm, Sweden (Gamla Stan Ochre Facades, Baltic Waterways)</option>
                <option value="eur_oslo">Oslo, Norway (Fjord Waterfront Glass, Dark Nordic Zinc & Timber)</option>
                <option value="eur_helsinki">Helsinki, Finland (National Romantic Granite, Neoclassical Marble)</option>
                <option value="eur_reykjavik">Reykjavik, Iceland (Corrugated Iron Houses, Basalt Harbor, Arctic Light)</option>
                <option value="eur_zurich">Zurich, Switzerland (Limmat River Bridges, Medieval Guild Houses)</option>
                <option value="eur_geneva">Geneva, Switzerland (Lake Promenade, Belle Époque Mansions, Jura Vista)</option>
                <option value="eur_munich">Munich, Germany (Bavarian Neoclassical, Marienplatz Gothic Arches)</option>
                <option value="eur_athens">Athens, Greece (Acropolis Marble Colonnades, Plaka Pastel Terraces)</option>
                <option value="eur_santorini">Santorini, Greece (Cliffside Whitewashed Cave Villas, Azure Domes)</option>
                <option value="eur_dubrovnik">Dubrovnik, Croatia (Polished Limestone Stradun, Fortress Walls)</option>
                <option value="eur_warsaw">Warsaw, Poland (Royal Old Town Facades, Sleek High-Tech Towers)</option>
                <option value="eur_brussels">Brussels, Belgium (Grand Place Gilded Guildhalls, Art Nouveau Iron)</option>
                <option value="eur_bruges">Bruges, Belgium (Medieval Flemish Step-Gables, Willow-Lined Canals)</option>
                <option value="eur_monaco">Monaco (Riviera Cliffside Palazzi, Yacht Harbor, Casino Esplanade)</option>
                <option value="eur_seville">Seville, Spain (Mudéjar Courtyards, Orange Tree Plazas, Wrought Iron)</option>
                <option value="eur_krakow">Krakow, Poland (Wawel Royal Stone, Medieval Rynek Cloth Hall)</option>
              </optgroup>
              <optgroup label="Asia (22 Cities)">
                <option value="asia_tokyo">Tokyo, Japan (Shinjuku Neon Layers, Ginza Architectural Glass)</option>
                <option value="asia_kyoto">Kyoto, Japan (Gion Wooden Machiya, Shoji Lattices, Moss Gardens)</option>
                <option value="asia_osaka">Osaka, Japan (Dotonbori Canal Neon, Vibrant Urban Food Alleys)</option>
                <option value="asia_seoul">Seoul, South Korea (Hanok Tiled Eaves, Futuristic Gangnam Glass)</option>
                <option value="asia_busan">Busan, South Korea (Gamcheon Pastel Hillside, Haeundae Coastal Towers)</option>
                <option value="asia_singapore">Singapore (Marina Bay High-Tech Biophilia, Peranakan Shophouses)</option>
                <option value="asia_bangkok">Bangkok, Thailand (Chao Phraya Gilded Spires, Street Night Markets)</option>
                <option value="asia_chiang_mai">Chiang Mai, Thailand (Lanna Teak Temples, Mist-Veiled Mountains)</option>
                <option value="asia_mumbai">Mumbai, India (Victorian Gothic Stone, Marine Drive Promenade)</option>
                <option value="asia_delhi">New Delhi, India (Red Sandstone Mughal Arches, Imperial Avenues)</option>
                <option value="asia_hong_kong">Hong Kong (Vertical Skyscraper Canyon, Victoria Harbour Ferries)</option>
                <option value="asia_taipei">Taipei, Taiwan (Ximending Neon Alleys, Japanese-Era Red Brick)</option>
                <option value="asia_shanghai">Shanghai, China (The Bund 1920s Neoclassical, Pudong Skyline)</option>
                <option value="asia_beijing">Beijing, China (Hutong Courtyards, Forbidden City Vermilion Walls)</option>
                <option value="asia_saigon">Ho Chi Minh City, Vietnam (French Colonial Stucco, Tree-Lined Avenues)</option>
                <option value="asia_hanoi">Hanoi, Vietnam (Old Quarter Narrow Tube Houses, Misty Hoan Kiem)</option>
                <option value="asia_kuala_lumpur">Kuala Lumpur, Malaysia (Petronas Stainless Towers, Moorish Arches)</option>
                <option value="asia_jakarta">Jakarta, Indonesia (Kota Tua Dutch Facades, Gleaming Skywalks)</option>
                <option value="asia_bali">Bali (Ubud), Indonesia (Carved Volcanic Stone Gates, Tiered Rice Paddies)</option>
                <option value="asia_manila">Manila, Philippines (Intramuros Fortified Stone Walls, Bay Sunset)</option>
                <option value="asia_colombo">Colombo, Sri Lanka (Bawa Tropical Modernism, Indian Ocean Shore)</option>
                <option value="asia_kathmandu">Kathmandu, Nepal (Carved Newar Wood Screens, Himalayan Mountain Air)</option>
              </optgroup>
              <optgroup label="Oceania (12 Cities)">
                <option value="oce_sydney">Sydney, Australia (Opera House Sails, Sandstone Rocks, Harbour Light)</option>
                <option value="oce_melbourne">Melbourne, Australia (Bluestone Laneways, Victorian Cast-Iron Verandahs)</option>
                <option value="oce_brisbane">Brisbane, Australia (Queenslander Timber Stilts, Subtropical Riverbanks)</option>
                <option value="oce_perth">Perth, Australia (Swan River Esplanade, Clean Western Sunlight)</option>
                <option value="oce_adelaide">Adelaide, Australia (Historic Sandstone Terraces, Parkland Rings)</option>
                <option value="oce_hobart">Hobart, Australia (Salamanca Sandstone Wharves, Mount Wellington Vista)</option>
                <option value="oce_gold_coast">Gold Coast, Australia (Gleaming Oceanfront Towers, Golden Sand Breaks)</option>
                <option value="oce_auckland">Auckland, New Zealand (Volcanic Harbour Cones, Waterfront Marinas)</option>
                <option value="oce_wellington">Wellington, New Zealand (Timber Hillside Cottages, Cook Strait Breeze)</option>
                <option value="oce_queenstown">Queenstown, New Zealand (Alpine Schist Lodges, Remarkables Mountain Peaks)</option>
                <option value="oce_christchurch">Christchurch, New Zealand (Avon River Willows, Contemporary Architecture)</option>
                <option value="oce_suva">Suva, Fiji (South Pacific Colonial Verandas, Lush Rain Coast)</option>
              </optgroup>
              <optgroup label="The Orient (Middle East, Levant, Silk Road, North Africa - 22 Cities)">
                <option value="ori_istanbul">Istanbul, Turkey (Bosphorus Waters, Byzantine Domes, Ottoman Minarets)</option>
                <option value="ori_dubai">Dubai, UAE (Burj Glass Spires, DIFC Marble Plazas, Desert Horizons)</option>
                <option value="ori_abu_dhabi">Abu Dhabi, UAE (White Marble Colonnades, Geometric Shade Domes)</option>
                <option value="ori_doha">Doha, Qatar (Museum of Islamic Art Limestone, Souq Waqif Mud Walls)</option>
                <option value="ori_muscat">Muscat, Oman (Low-Rise Whitewashed Coast, Hajar Mountain Forts)</option>
                <option value="ori_riyadh">Riyadh, Saudi Arabia (Al Masmak Clay Fortress, KAFD Geometric Glass)</option>
                <option value="ori_alula">AlUla, Saudi Arabia (Hegra Carved Sandstone Tombs, Golden Canyon Dusk)</option>
                <option value="ori_cairo">Cairo, Egypt (Historic Islamic Minarets, Golden Nile Atmospheric Haze)</option>
                <option value="ori_alexandria">Alexandria, Egypt (Corniche Sea Promenade, Greco-Roman Heritage)</option>
                <option value="ori_luxor">Luxor, Egypt (Monumental Karnak Sandstone Hypostyle, Desert Cliffs)</option>
                <option value="ori_marrakech">Marrakech, Morocco (Ochre Tadelakt Walls, Zellij Fountains, Lantern Glow)</option>
                <option value="ori_casablanca">Casablanca, Morocco (Hassan II Oceanfront Mosque, Mauresque Art Deco)</option>
                <option value="ori_fes">Fes, Morocco (Medieval Walled Medina Alleys, Carved Cedar Madrasas)</option>
                <option value="ori_beirut">Beirut, Lebanon (Levantine Triple-Arched Sandstone, Coastal Corniche)</option>
                <option value="ori_amman">Amman, Jordan (Terraced Limestone Hillside Cubes, Desert Twilight)</option>
                <option value="ori_petra">Petra, Jordan (Rosy Sandstone Siq, Carved Treasury Facade)</option>
                <option value="ori_jerusalem">Jerusalem (Golden Limestone Walls, Arched Passageways, Olive Groves)</option>
                <option value="ori_samarkand">Samarkand, Uzbekistan (Registan Azure-Glazed Tiles, Turquoise Domes)</option>
                <option value="ori_bukhara">Bukhara, Uzbekistan (Kalyan Baked Brickwork, Silk Road Trading Domes)</option>
                <option value="ori_isfahan">Isfahan, Iran (Naqsh-e Jahan Mosaic Tiles, Vaulted Arched Bridges)</option>
                <option value="ori_baku">Baku, Azerbaijan (Medieval Shirvanshah Stone, Futuristic Flame Glass)</option>
                <option value="ori_tbilisi">Tbilisi, Georgia (Carved Wooden Lace Balconies, Narikala Fortress)</option>
              </optgroup>
            </select>
          </div>
          <div class="field-group">
            <label for="geographicVibeSelect">Geographic Vibe <span class="hint">Architecture & Light</span></label>
            <select id="geographicVibeSelect" onchange="onGeographicVibeChange()">
              <option value="none">Universal / Natural Environment (No Specific Architecture)</option>
              <optgroup label="Historic & Classical Architecture">
                <option value="haussmann" selected>Haussmannian Limestone, Ornate Balconies & Zinc Mansards</option>
                <option value="cast_iron_soho">Historic Cast-Iron Facades, Fire Escapes & Belgian Block Cobblestones</option>
                <option value="georgian_brick">Refined Georgian Brickwork, Black Iron Railings & Muted Overcast</option>
                <option value="classical_marble">Classical Marble Porticos, Fluted Colonnades & Deep Carved Shadows</option>
                <option value="medieval_fortress">Ancient Fortress Stone, Medieval Cobblestone Alleys & Timber Beams</option>
                <option value="baroque_colonial">Weathered Pastel Stucco, Baroque Curves & Glazed Azulejos</option>
                <option value="gothic_stone">Gothic Sandstone Spires, Leaded Windows & Deep Vaulted Shadows</option>
              </optgroup>
              <optgroup label="Modern, Industrial & Urban Atmosphere">
                <option value="modern_skyscrapers">Modernist Glass Skyscrapers, Steel Cantilevers & Rooftop Horizons</option>
                <option value="industrial_brick">Industrial Red-Brick Warehouses, Steel Mullions & Weathered Patina</option>
                <option value="brutalist_concrete">Brutalist Board-Formed Concrete, Angular Monoliths & Deep Shadows</option>
                <option value="art_deco_brass">Art Deco Geometric Terrazzo, Fluted Pillars & Warm Brass Accents</option>
                <option value="megacity_flyovers">Sprawling Multi-Level Flyovers, Kinetic Traffic Streaks & Distant Glow</option>
                <option value="narrow_neon_alleys">Rain-Slicked Narrow Alleys, Neon Signage Glow & Wet Puddle Reflections</option>
                <option value="urban_noir_sodium">Steamy Asphalt Night, High-Contrast Sodium Vapor & Deep Shadows</option>
              </optgroup>
              <optgroup label="Regional, Coastal & Environmental Archetypes">
                <option value="mediterranean_whitewash">Sun-Bleached Whitewashed Stucco, Terracotta Tiles & Azure Sea</option>
                <option value="tuscan_terracotta">Terracotta Terraces, Cypress Avenues & Warm Golden Dust</option>
                <option value="traditional_timber_lattice">Traditional Cedar Timber Lattices, Sliding Shoji & Paper Lanterns</option>
                <option value="desert_sandstone_oasis">Carved Desert Sandstone, Earthy Adobe Walls & Geometric Slit Shadows</option>
                <option value="tropical_oceanfront">Ocean Palms, Humid Sea Spray & High-Contrast Tropical Sunlight</option>
                <option value="maritime_harbor">Active Maritime Wharves, Weathered Timber Piers & Salt Fog</option>
                <option value="alpine_chalet">High Alpine Schist Stone, Heavy Timber Logs & Crisp Mountain Air</option>
                <option value="nordic_minimalist">Nordic Granite Slabs, Mossy Pine Fringes & Clean Scandinavian Daylight</option>
                <option value="subtropical_courtyard">Verdant Courtyard, Tiered Stone Fountains & Cascading Bougainvillea</option>
                <option value="river_embankment">Foggy River Embankment, Arched Stone Viaducts & Gaslamp Haze</option>
                <option value="oriental_geometric_mosaic">Islamic Geometric Zellij Tiles, Horseshoe Arches & Pierced Brass Lanterns</option>
              </optgroup>
            </select>
          </div>
        </div>

        <div class="field-row">
          <div class="field-group" style="grid-column: 1 / -1;">
            <label for="wardrobeInput">Wardrobe / Styling</label>
            <input type="text" id="wardrobeInput" placeholder="e.g. tailored wool coat, silk scarf" oninput="debounceCompile()">
          </div>
        </div>

        <!-- Hidden backward-compatibility shim for legacy scripts -->
        <select id="cityVibeSelect" style="display:none;" onchange="onCityVibeChange()">
          <option value="none">Universal / Anywhere</option>
          <option value="paris">Paris, France</option>
          <option value="tokyo">Tokyo, Japan</option>
          <option value="nyc">New York, USA</option>
          <option value="mediterranean">Mediterranean</option>
          <option value="london">London, UK</option>
          <option value="milan">Milan, Italy</option>
          <option value="scandinavia">Scandinavia</option>
        </select>
      </div>

      <!-- REFERENCE IMAGE & ANTI-DRIFT STUDIO -->
      <div class="panel-section" id="refImageSection">
        <div class="section-header">
          <div class="section-title">Reference Image & Anti-Drift Engine</div>
          <div class="section-meta" id="refModeBadge" style="color: var(--text-muted); font-family: var(--font-mono); font-size: 0.68rem;">NO IMAGE ATTACHED</div>
        </div>

        <!-- Local Image Drag & Drop / File Browser Area (file input placed OUTSIDE dropzone to prevent click bubbling recursion) -->
        <input type="file" id="refFileInput" accept="image/*" style="display: none;" onchange="handleFileSelect(event)">
        <div class="ref-dropzone" id="refDropzone" onclick="openRefFileBrowser(event)">
          
          <div id="dropzoneEmpty" style="padding: 0.5rem 0;">
            <svg width="26" height="26" fill="none" stroke="currentColor" stroke-width="1.8" viewBox="0 0 24 24" style="color: var(--accent-cyan); margin-bottom: 0.35rem;">
              <path d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z"></path>
            </svg>
            <div style="font-weight: 600; font-size: 0.8rem; color: #fff;">Click, Drag &amp; Drop, or Paste (Cmd+V) Local Reference Image</div>
            <div style="font-size: 0.68rem; color: var(--text-muted); font-family: var(--font-mono); margin-top: 0.15rem;">
              Supports JPG, PNG, WEBP, HEIC, TIFF // 100% Local Hardware Processing
            </div>
            <div style="margin-top: 0.45rem; display: flex; gap: 0.4rem; justify-content: center; flex-wrap: wrap;">
              <label for="refFileInput" class="pill-btn" style="font-size: 0.68rem; padding: 3px 10px; background: rgba(16, 185, 129, 0.16); border: 1px solid var(--accent-green); color: var(--accent-green); font-weight: 700; cursor: pointer; display: inline-flex; align-items: center;" onclick="event.stopPropagation();">
                📂 Browse Mac Reference Image...
              </label>
              <button type="button" class="pill-btn" style="font-size: 0.65rem; padding: 2px 9px; border-color: rgba(245, 158, 11, 0.4); color: var(--accent-amber);" onclick="event.stopPropagation(); enableProductLockDirect();">
                📦 Or Configure 100% Commercial SKU Approval Gate Directly
              </button>
              <button type="button" class="pill-btn" style="font-size: 0.65rem; padding: 2px 9px; border-color: rgba(6, 182, 212, 0.55); color: var(--accent-cyan);" onclick="event.stopPropagation(); openPhotonQCModal('export');">
                ⚡ Open PhotonQC Neural SR, Restoration &amp; QC Lab
              </button>
            </div>
          </div>
          
          <!-- Image preview when loaded -->
          <div id="dropzonePreview" style="display: none; width: 100%; align-items: center; gap: 0.85rem; text-align: left;">
            <img id="refThumb" src="" alt="Reference thumbnail" style="width: 68px; height: 68px; object-fit: cover; border-radius: 6px; border: 1px solid var(--border-subtle); flex-shrink: 0;">
            <div style="flex: 1; min-width: 0;">
              <div id="refFileName" style="font-weight: 700; font-size: 0.8rem; color: #fff; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">image.jpg</div>
              <div id="refDimensions" style="font-size: 0.7rem; color: var(--accent-cyan); font-family: var(--font-mono); margin-top: 0.15rem;">1920x1080 (16:9)</div>
              <div style="display: flex; gap: 0.4rem; margin-top: 0.45rem; flex-wrap: wrap;">
                <button type="button" class="btn-ref-action" onclick="syncRefAspectRatio(event)">
                  <span>📐 Match Rig AR</span>
                </button>
                <button type="button" class="btn-ref-action" style="border-color: rgba(139,92,246,0.5); color: #c4b5fd;" onclick="event.stopPropagation(); if(refData && refData.saved_path) sendQwenRenderToLaplacianLab(refData.saved_path);">
                  <span>🔺 4X Laplacian Lab</span>
                </button>
                <button type="button" class="btn-ref-action btn-ref-danger" onclick="clearRefImage(event)">
                  <span>✕ Remove</span>
                </button>
              </div>
            </div>
          </div>
        </div>

        <!-- Reference Workflow Modes & Anti-Drift Controls -->
        <div id="refControls" style="display: none; flex-direction: column; gap: 0.75rem; margin-top: 0.15rem;">
          <div style="background: rgba(16, 185, 129, 0.08); border: 1px solid rgba(16, 185, 129, 0.35); border-radius: 8px; padding: 0.7rem;">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.4rem; margin-bottom: 0.4rem;">
              <strong style="font-size: 0.75rem; color: var(--accent-green); font-family: var(--font-mono);">👁️ LOCAL VISION PROMPT ADVISOR (MUSE-GLIMMER 1.5 / OLLAMA • UNRESTRICTED)</strong>
              <span id="visionAdvisorStatusBadge" style="font-size: 0.65rem; font-family: var(--font-mono); color: var(--text-muted);">Checking local Ollama...</span>
            </div>
            <div style="font-size: 0.69rem; color: var(--text-secondary); margin-bottom: 0.5rem; line-height: 1.35;">
              Reads your attached photo locally with <strong>Muse-Glimmer 1.5 Uncensored Vision (30B Q6)</strong> (zero cloud filters) + applies your desired outcome below to write the scene prompt and generate <strong>3 different calibrated camera options</strong>. Auto-unloads RAM immediately after answering.
            </div>
            <div style="display: flex; flex-direction: column; gap: 0.45rem;">
              <input type="text" class="custom-input" id="visionGoalInput" placeholder="Desired outcome from photo (optional): e.g. Man in the photo in a snowing day, fog evening..." style="font-size: 0.75rem;">
              <div style="display: flex; gap: 0.45rem; flex-wrap: wrap; align-items: center;">
                <select id="visionModelSelect" style="flex: 1; min-width: 170px; background: var(--bg-input); border: 1px solid var(--border-subtle); color: #fff; padding: 0.38rem 0.5rem; border-radius: 5px; font-size: 0.71rem; font-family: var(--font-mono);">
                  <option value="">Auto (Muse-Glimmer 1.5 Uncensored Vision / Best Installed)</option>
                </select>
                <button type="button" id="btnRunVisionAdvisor" onclick="runVisionPromptAdvisor()" style="background: linear-gradient(135deg, #10b981 0%, #059669 100%); border: 1px solid rgba(52, 211, 153, 0.6); color: #fff; padding: 0.42rem 0.85rem; border-radius: 6px; font-size: 0.73rem; font-family: var(--font-mono); font-weight: 700; cursor: pointer;">
                  <span id="btnVisionAdvisorText">👁️ Analyze Photo → Prompt + 3 Cameras</span>
                </button>
              </div>
              <div id="visionSummaryBox" style="display: none; margin-top: 0.25rem; padding: 0.55rem; border-radius: 6px; background: rgba(9, 12, 16, 0.75); border: 1px solid rgba(16, 185, 129, 0.3); font-size: 0.71rem; line-height: 1.4; color: #e2e8f0;"></div>
            </div>
          </div>
          <div style="background: rgba(139, 92, 246, 0.12); border: 1px solid rgba(167, 139, 250, 0.4); border-radius: 6px; padding: 0.5rem 0.65rem; font-size: 0.7rem; color: #ddd6fe; line-height: 1.35;">
            <strong style="color: #fff;">Subject Reference + Custom Prompt Workflow:</strong> Attach your subject photo here + type your custom scene in <strong>02. Scene Creative Intent</strong> &rarr; click <strong>Generate Image Locally (Qwen-Image-2.1-Turbo M5 Metal)</strong>. Select <strong>🎯 Subject + Prompt</strong> below to lock facial identity/body build while changing the pose, outfit, or setting.
          </div>
          <div class="field-group">
            <label>Reference Workflow Mode</label>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(88px, 1fr)); gap: 0.35rem;">
              <button type="button" class="mode-card active" id="btnModeRestore" onclick="setRefMode('restore')">
                <div style="font-size: 0.72rem; font-weight: 700; color: #fff;">🔬 Remaster</div>
                <div style="font-size: 0.60rem; color: var(--text-muted); margin-top: 0.15rem; line-height: 1.2;">
                  1:1 Identity & 150MP
                </div>
              </button>
              <button type="button" class="mode-card" id="btnModeSequentialRecon" onclick="setRefMode('sequential_recon')">
                <div style="font-size: 0.72rem; font-weight: 700; color: #fff;">⚡ Recon 4x</div>
                <div style="font-size: 0.60rem; color: var(--accent-cyan); margin-top: 0.15rem; line-height: 1.2;">
                  2-Stage GFX 100 II
                </div>
              </button>
              <button type="button" class="mode-card" id="btnModeDepixelate" onclick="setRefMode('depixelate')">
                <div style="font-size: 0.72rem; font-weight: 700; color: #fff;">✨ De-Pixelate</div>
                <div style="font-size: 0.60rem; color: var(--accent-rose); margin-top: 0.15rem; line-height: 1.2;">
                  GFX100RF & Skin
                </div>
              </button>
              <button type="button" class="mode-card" id="btnModeProduct" onclick="setRefMode('product')">
                <div style="font-size: 0.72rem; font-weight: 700; color: #fff;">📦 Product Lock</div>
                <div style="font-size: 0.60rem; color: var(--accent-amber); margin-top: 0.15rem; line-height: 1.2;">
                  100% SKU Gate
                </div>
              </button>
              <button type="button" class="mode-card" id="btnModeTransform" onclick="setRefMode('transform')">
                <div style="font-size: 0.72rem; font-weight: 700; color: #fff;">🎯 Subject + Prompt</div>
                <div style="font-size: 0.60rem; color: var(--text-muted); margin-top: 0.15rem; line-height: 1.2;">
                  Lock subject, follow prompt
                </div>
              </button>
              <button type="button" class="mode-card" id="btnModeOutpaint" onclick="setRefMode('outpaint')">
                <div style="font-size: 0.72rem; font-weight: 700; color: #fff;">📐 Outpaint</div>
                <div style="font-size: 0.60rem; color: var(--text-muted); margin-top: 0.15rem; line-height: 1.2;">
                  Head-to-toe shoes
                </div>
              </button>
            </div>
          </div>

          <!-- Sequential Reconstruction 4x Panel -->
          <div id="seqReconPanel" style="display: none; background: rgba(6, 182, 212, 0.05); border: 1px solid rgba(6, 182, 212, 0.25); border-radius: 8px; padding: 0.75rem; margin-top: 0.15rem;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.45rem;">
              <span style="font-size: 0.76rem; font-weight: 700; color: var(--accent-cyan); text-transform: uppercase; letter-spacing: 0.05em;">
                ⚡ Sequential Reconstruction-to-4x Orchestrator v1.0
              </span>
              <span style="font-size: 0.65rem; color: var(--accent-cyan); font-family: var(--font-mono);">
                8-Point Quality Gate Active
              </span>
            </div>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.5rem;">
              <div class="field-group">
                <label for="processingPathSelect" style="font-size: 0.68rem;">Processing Router Path</label>
                <select id="processingPathSelect" onchange="debounceCompile()" style="font-size: 0.74rem;">
                  <option value="path_b" selected>Path B: Low Detail / Generative Micro-Detail (Default)</option>
                  <option value="path_a">Path A: Clean High-Quality Source (Conservative 4x)</option>
                  <option value="path_c">Path C: Text, Logo &amp; Diagram Sensitive</option>
                  <option value="path_d">Path D: Faces, Identity &amp; Skin Sensitive</option>
                </select>
              </div>
              <div class="field-group">
                <label style="font-size: 0.68rem;">Hardware Target &amp; Benchmark</label>
                <div style="font-size: 0.74rem; padding: 0.45rem 0.6rem; background: var(--bg-input); border: 1px solid var(--border-subtle); border-radius: 6px; color: var(--accent-cyan); font-family: var(--font-mono);">
                  Fujifilm GFX 100 II (102MP Medium Format)
                </div>
              </div>
            </div>
          </div>

          <!-- Commercial SKU & Product Reference Lock Section -->
          <div id="productFidelityPanel" style="display: none; background: rgba(245, 158, 11, 0.05); border: 1px solid rgba(245, 158, 11, 0.25); border-radius: 8px; padding: 0.75rem; margin-top: 0.15rem;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.45rem;">
              <span style="font-size: 0.76rem; font-weight: 700; color: var(--accent-amber); text-transform: uppercase; letter-spacing: 0.05em;">
                🔒 100% Commercial SKU Approval Gate
              </span>
              <label class="check-item" style="font-size: 0.70rem; color: var(--accent-amber); margin-bottom: 0;">
                <input type="checkbox" id="chkApprovalGate" checked onchange="debounceCompile()"> 100% Gate Enforced
              </label>
            </div>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.5rem;">
              <div class="field-group">
                <label for="productCropInput" style="font-size: 0.68rem;">Product-Reference Crop Anchor</label>
                <input type="text" id="productCropInput" placeholder="e.g. assets/perfume_crop.png" oninput="debounceCompile()" style="font-size: 0.74rem;">
              </div>
              <div class="field-group">
                <label for="skuColorInput" style="font-size: 0.68rem;">SKU Color Integrity (Pantone/Hex)</label>
                <input type="text" id="skuColorInput" placeholder="e.g. Pantone 296 C Deep Navy (#001F3F)" oninput="debounceCompile()" style="font-size: 0.74rem;">
              </div>
              <div class="field-group">
                <label for="capGeometryInput" style="font-size: 0.68rem;">Cap & Closure Geometry</label>
                <input type="text" id="capGeometryInput" placeholder="e.g. brushed aluminum screw cap, 48 ridges" oninput="debounceCompile()" style="font-size: 0.74rem;">
              </div>
              <div class="field-group">
                <label for="labelKerningInput" style="font-size: 0.68rem;">Label Kerning & Typography</label>
                <input type="text" id="labelKerningInput" placeholder="e.g. optical kerning locked, exact letter spacing" oninput="debounceCompile()" style="font-size: 0.74rem;">
              </div>
              <div class="field-group">
                <label for="materialFinishInput" style="font-size: 0.68rem;">Material Finish & Specular</label>
                <input type="text" id="materialFinishInput" placeholder="e.g. frosted cosmetic glass, matte paper label" oninput="debounceCompile()" style="font-size: 0.74rem;">
              </div>
              <div class="field-group">
                <label for="seamsInput" style="font-size: 0.68rem;">Manufacturing Seams & Parting Lines</label>
                <input type="text" id="seamsInput" placeholder="e.g. subtle glass mold seam along lateral edge" oninput="debounceCompile()" style="font-size: 0.74rem;">
              </div>
            </div>
          </div>

          <!-- Content Classification & Reproduction Directive -->
          <div class="field-group" style="margin-top: 0.15rem;">
            <label for="contentTypeSelect">Content Classification (Auto-Suppresses DoF/Grain for Flat Scans)</label>
            <select id="contentTypeSelect" onchange="debounceCompile()">
              <option value="photograph" selected>Photograph (Standard Realistic Camera Optics)</option>
              <option value="portrait">Portrait (Human Skin Override Priority Target)</option>
              <option value="product_photo">Product Photography (Commercial Clean Acutance)</option>
              <option value="document_scan">Document Scan (Flat Reproduction / Zero DoF Falloff)</option>
              <option value="poster_or_flyer">Poster / Flyer (Flat Reproduction / Suppress Vignette)</option>
              <option value="meme_or_infographic">Meme / Infographic (Flat Digital Reproduction)</option>
              <option value="ui_or_screenshot">UI / Screenshot (Flat Digital Reproduction)</option>
              <option value="mixed_content">Mixed Content (Hybrid Photographic & Graphics)</option>
            </select>
          </div>

          <!-- Extreme Anti-Drift Fidelity Slider -->
          <div class="field-group">
            <div style="display: flex; justify-content: space-between; align-items: center;">
              <label for="fidelitySlider">Anti-Drift Fidelity Lock</label>
              <span id="fidelityVal" style="font-family: var(--font-mono); font-size: 0.74rem; color: var(--accent-cyan); font-weight: 700;">95% (Extreme Anti-Drift)</span>
            </div>
            <input type="range" id="fidelitySlider" min="50" max="100" value="95" style="width: 100%; accent-color: var(--accent-cyan); cursor: pointer;" oninput="onFidelitySliderChange()">
            <div style="display: flex; justify-content: space-between; font-size: 0.65rem; color: var(--text-muted); font-family: var(--font-mono);">
              <span>50% (Flexible)</span>
              <span>80% (Balanced)</span>
              <span>100% (1:1 Strict)</span>
            </div>
          </div>

          <!-- Preserved Element Checkboxes & Skin Realism Overrides -->
          <div class="field-group">
            <label>Biometric, Structural & Optical Overrides</label>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.4rem; margin-top: 0.2rem;">
              <label class="check-item"><input type="checkbox" id="chkFacial" checked onchange="debounceCompile()"> Facial Geometry & Bones</label>
              <label class="check-item"><input type="checkbox" id="chkGaze" checked onchange="debounceCompile()"> Eye Shape & Gaze</label>
              <label class="check-item"><input type="checkbox" id="chkProportions" checked onchange="debounceCompile()"> Anatomical Proportions</label>
              <label class="check-item"><input type="checkbox" id="chkLighting" onchange="debounceCompile()"> Lighting Falloff Mood</label>
              <label class="check-item"><input type="checkbox" id="chkSkinRealism" checked onchange="debounceCompile()"> Skin Realism (Ban Pore Stamp)</label>
              <label class="check-item"><input type="checkbox" id="chkTextPreserve" checked onchange="debounceCompile()"> Strict OCR & Text Lock</label>
            </div>
          </div>
        </div>
      </div>

      <!-- 3. OPTICAL DIALS & APERTURE -->
      <div class="panel-section">
        <div class="section-header">
          <div class="section-title">03. Optical Aperture & Depth of Field</div>
          <div class="section-meta" id="apertureMeta">f/2.8 Target</div>
        </div>
        <div class="field-group">
          <label>Aperture Ring <span class="hint" id="dofHint">Smooth editorial falloff, tack-sharp subject</span></label>
          <div class="dial-group">
            <button class="dial-btn" onclick="setAperture('f/1.2')">f/1.2</button>
            <button class="dial-btn" onclick="setAperture('f/1.4')">f/1.4</button>
            <button class="dial-btn" onclick="setAperture('f/2.0')">f/2.0</button>
            <button class="dial-btn active" onclick="setAperture('f/2.8')">f/2.8</button>
            <button class="dial-btn" onclick="setAperture('f/4.0')">f/4</button>
            <button class="dial-btn" onclick="setAperture('f/5.6')">f/5.6</button>
            <button class="dial-btn sweet-spot" onclick="setAperture('f/8.0')">f/8</button>
            <button class="dial-btn" onclick="setAperture('f/11')">f/11</button>
          </div>
        </div>
        <div class="field-row">
          <div class="field-group">
            <label for="filterSelect">Glass & Optical Filter</label>
            <select id="filterSelect" onchange="debounceCompile()">
              <option value="none">None / Maximum Optical MTF Acutance</option>
              <option value="pro_mist_eighth">Tiffen Black Pro-Mist 1/8 (Gentle Highlight Bloom)</option>
              <option value="pro_mist_quarter">Tiffen Black Pro-Mist 1/4 (Noticeable Cine Glow)</option>
              <option value="hollywood_black">Schneider Hollywood Black Magic (Dermal Micro-Bloom)</option>
              <option value="cpl">Circular Polarizer (CPL Glare Suppression)</option>
              <option value="anamorphic_streak">Anamorphic 2x Cylindrical (Horizontal Flare & Oval Bokeh)</option>
            </select>
          </div>
          <div class="field-group">
            <label for="aspectSelect">Frame Aspect Ratio & Resolution</label>
            <select id="aspectSelect" onchange="debounceCompile()">
              <option value="9:11" selected>9:11 (12MP PNG, 3132x3828 — High-End Editorial Portrait)</option>
              <option value="4:5">4:5 (12MP PNG, 3100x3875 — Standard Portrait)</option>
              <option value="3:2">3:2 (12MP PNG, 4248x2832 — Classic 35mm)</option>
              <option value="4:3">4:3 (12MP PNG, 4000x3000 — Medium Format Standard)</option>
              <option value="5:4">5:4 (12MP PNG, 3875x3100 — Large Format Sheet)</option>
              <option value="16:9">16:9 (8K UHD, 7680x4320, 33.2MP uncompressed)</option>
              <option value="1:1">1:1 (12MP PNG, 3464x3464 — Square 6x6)</option>
              <option value="21:9">21:9 (Anamorphic Scope)</option>
              <option value="9:16">9:16 (Vertical Story)</option>
            </select>
          </div>
        </div>
      </div>

      <!-- 4. LIGHTING RIG & EMULSION / FILM SCIENCE -->
      <div class="panel-section">
        <div class="section-header">
          <div class="section-title">04. Light Transport & Color Science</div>
        </div>
        <div class="field-group">
          <label for="lightingSelect">Lighting Rig & Modifiers</label>
          <select id="lightingSelect" onchange="debounceCompile()">
            <option value="strobe_para" selected>Studio Strobe: 35-45° Directional Key + Black Flag Negative Fill (Deep Contrast)</option>
            <option value="window_daylight">Directional Daylight with Soft Diffusion, Organic Natural Falloff</option>
            <option value="beauty_dish">High-Fashion Beauty Dish with 20° Honeycomb Grid & Diffuser Sock</option>
            <option value="rembrandt_key">Dramatic Chiaroscuro / Rembrandt Single-Source Key (4:1 Contrast Ratio)</option>
            <option value="golden_hour">Low-Angle Golden Hour Sunlight with Unbleached Muslin Bounce</option>
            <option value="hard_flash">Direct Hard On-Camera Strobe with High-Contrast Falloff (90s Editorial)</option>
            <option value="tungsten_candle">Practical Low-Light Tungsten & Candlelight (Barry Lyndon Style)</option>
            <option value="architectural_skylight">Diffused Architectural Clerestory Daylight with Clean Tonal Roll-off</option>
          </select>
        </div>
        <div class="field-group">
          <label for="skinLightingSelect">Skin & Texture Lighting Modifier <span class="hint">(Specialized Dermal Physics)</span></label>
          <select id="skinLightingSelect" onchange="debounceCompile()">
            <option value="none" selected>None / Natural Scene Falloff (Standard)</option>
            <option value="raking_hard_key">Raking Hard Key (75–85° Grazing Angle // Micro-Relief, Follicles & Vellus Hair)</option>
            <option value="cross_polarized_flash">Cross-Polarized Flash (90° Dual Polarizers // Zero Glare Matte Subsurface Melanin)</option>
            <option value="hard_backlight_rim">Hard Backlight Rim (180° Kicker // Vellus Fuzz & Hair Flyaway Edge Separation)</option>
          </select>
        </div>
        <div class="field-row">
          <div class="field-group">
            <label for="filmStockSelect">Film Stock / Sensor Profile</label>
            <select id="filmStockSelect" onchange="debounceCompile()">
              <option value="digital_raw" selected>Digital Raw (16-bit Uncompressed Linear Latitude)</option>
              <option value="portra_400">Kodak Professional Portra 400 (Warm Dermal Tones & Pastel Roll-off)</option>
              <option value="portra_160">Kodak Professional Portra 160 (Ultra-Fine Grain Fashion)</option>
              <option value="tri_x_400">Kodak Tri-X 400 (High-Contrast Silver Halide Monochrome)</option>
              <option value="ilford_hp5">Ilford HP5 Plus (Gentle Classic Silver Halide Monochrome)</option>
              <option value="provia_100f">Fujifilm Provia 100F (Natural Professional Slide Film)</option>
              <option value="classic_chrome">Fujifilm Classic Chrome (Documentary Muted Contrast)</option>
              <option value="cinestill_800t">Cinestill 800T (Tungsten Cinema Stock with Red Halation)</option>
              <option value="arri_logc4">ARRI LogC4 / Kodak 2383 Print Profile</option>
            </select>
          </div>
          <div class="field-group">
            <label for="shutterSelect">Shutter & Motion</label>
            <select id="shutterSelect" onchange="debounceCompile()">
              <option value="sync_1600" selected>1/1600s Leaf Shutter Flash Freeze</option>
              <option value="sync_400">1/400s High-Speed Sync (Sony a1 II Stacked Freeze)</option>
              <option value="sync_500">1/500s Strobe Synchronized Action Freeze</option>
              <option value="shutter_125">1/125s Natural Handheld Shutter</option>
              <option value="shutter_180">180° Cinema Shutter Angle (1/48s Cadence)</option>
              <option value="shutter_drag">1/15s Shutter Drag with Rear-Curtain Flash</option>
            </select>
          </div>
        </div>
      </div>

      <!-- 05. PIONEER PRECISION SUITES -->
      <div class="panel-section">
        <div class="section-header">
          <div class="section-title">05. Industry-Pioneering Precision Suites</div>
          <div class="section-meta" style="color: var(--accent-cyan);">Hands • Anamorphic • Advertising</div>
        </div>

        <!-- Tool 1: Biomechanical Hand & Finger Precision Gate -->
        <div style="background: rgba(6, 182, 212, 0.04); border: 1px solid rgba(6, 182, 212, 0.22); border-radius: 8px; padding: 0.75rem; margin-bottom: 0.65rem;">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.45rem;">
            <span style="font-size: 0.76rem; font-weight: 700; color: var(--accent-cyan); text-transform: uppercase; letter-spacing: 0.05em;">
              🖐️ Hand Precision Gate (5-Point Grip Lock)
            </span>
            <label class="check-item" style="font-size: 0.70rem; color: var(--accent-cyan); margin-bottom: 0;">
              <input type="checkbox" id="chkHandLock" onchange="debounceCompile()"> Hand Lock Active
            </label>
          </div>
          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.5rem;">
            <div class="field-group">
              <label for="gripTypeSelect" style="font-size: 0.68rem;">Anatomical Grip Type</label>
              <select id="gripTypeSelect" onchange="debounceCompile()" style="font-size: 0.74rem;">
                <option value="default" selected>Default / Auto Grip</option>
                <option value="palm_support">Palm Support (Flat resting, open MCP joints)</option>
                <option value="precision_pinch">Precision Pinch (Thumb + forefinger pad contact, blanching)</option>
                <option value="cylindrical_wrap">Cylindrical Wrap (Curling digits 2-5, thumb opposition)</option>
                <option value="relaxed_rest">Relaxed Rest (Gentle natural finger arc cascade)</option>
                <option value="open_palm">Open Palm (Extended planar metacarpals & splay)</option>
              </select>
            </div>
            <div class="field-group">
              <label for="handDetailsInput" style="font-size: 0.68rem;">Micro-Anatomy / Nail Beds / Blanching</label>
              <input type="text" id="handDetailsInput" placeholder="e.g. visible lunula, natural cuticles, contact blanching..." oninput="debounceCompile()" style="font-size: 0.74rem;">
            </div>
          </div>
        </div>

        <!-- Tool 2: Cinema Anamorphic Optics & Flare Engine -->
        <div style="background: rgba(168, 85, 247, 0.04); border: 1px solid rgba(168, 85, 247, 0.22); border-radius: 8px; padding: 0.75rem; margin-bottom: 0.65rem;">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.45rem;">
            <span style="font-size: 0.76rem; font-weight: 700; color: #c084fc; text-transform: uppercase; letter-spacing: 0.05em;">
              🎬 Cinema Anamorphic Optics & Flare Engine
            </span>
            <label class="check-item" style="font-size: 0.70rem; color: #c084fc; margin-bottom: 0;">
              <input type="checkbox" id="chkAnamorphic" onchange="debounceCompile()"> Anamorphic Engine
            </label>
          </div>
          <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 0.5rem;">
            <div class="field-group">
              <label for="squeezeSelect" style="font-size: 0.68rem;">Squeeze Factor</label>
              <select id="squeezeSelect" onchange="debounceCompile()" style="font-size: 0.74rem;">
                <option value="default" selected>Auto (2.0x Scope)</option>
                <option value="2.0x">2.0x True Scope</option>
                <option value="1.8x">1.8x Modern Cinema</option>
                <option value="1.5x">1.5x Full-Frame</option>
                <option value="1.33x">1.33x 16:9 Sensor</option>
                <option value="1.0x">1.0x Spherical</option>
              </select>
            </div>
            <div class="field-group">
              <label for="streakFlareSelect" style="font-size: 0.68rem;">Streak Flare</label>
              <select id="streakFlareSelect" onchange="debounceCompile()" style="font-size: 0.74rem;">
                <option value="none" selected>None (Clean)</option>
                <option value="cyan_blue">Cyan-Blue Sci-Fi Streak</option>
                <option value="warm_gold">Warm Amber-Gold Flare</option>
                <option value="neutral_silver">Neutral Silver Acutance</option>
                <option value="vintage_magenta">Vintage Magenta Flare</option>
              </select>
            </div>
            <div class="field-group">
              <label for="irisBladesSelect" style="font-size: 0.68rem;">Aperture Iris</label>
              <select id="irisBladesSelect" onchange="debounceCompile()" style="font-size: 0.74rem;">
                <option value="default" selected>Default Iris</option>
                <option value="14_blade_circular">14-Blade Circular (Smooth 2:1 Ovals)</option>
                <option value="9_blade_rounded">9-Blade Rounded (18-Point Sunstars)</option>
                <option value="8_blade_octagonal">8-Blade Octagonal (8-Point Diffraction)</option>
                <option value="6_blade_hexagonal">6-Blade Hexagonal (Vintage Diffraction)</option>
              </select>
            </div>
          </div>
        </div>

        <!-- Tool 3: Commercial Advertising Suite (Gobo + Grip + Copy-Space + Safe-Zone) -->
        <div style="background: rgba(245, 158, 11, 0.04); border: 1px solid rgba(245, 158, 11, 0.22); border-radius: 8px; padding: 0.75rem;">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.45rem;">
            <span style="font-size: 0.76rem; font-weight: 700; color: var(--accent-amber); text-transform: uppercase; letter-spacing: 0.05em;">
              📐 Commercial Advertising Suite (Gobo & Ad Safe-Zones)
            </span>
          </div>
          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.5rem;">
            <div class="field-group">
              <label for="goboSelect" style="font-size: 0.68rem;">Gobo Projection Cookie</label>
              <select id="goboSelect" onchange="debounceCompile()" style="font-size: 0.74rem;">
                <option value="none" selected>None (Clean Studio Key)</option>
                <option value="venetian_blinds">Venetian Blinds (Cinematic Slits)</option>
                <option value="dappled_foliage">Dappled Foliage / Monstera</option>
                <option value="window_panes">Architectural Window Mullions</option>
                <option value="geometric_slits">Modern Geometric Slits</option>
                <option value="prism_fracture">Prism Refraction Shadow</option>
              </select>
            </div>
            <div class="field-group">
              <label for="gripModifierSelect" style="font-size: 0.68rem;">Studio Grip Modifier</label>
              <select id="gripModifierSelect" onchange="debounceCompile()" style="font-size: 0.74rem;">
                <option value="none" selected>None (Standard Reflector)</option>
                <option value="beauty_dish_honeycomb">Beauty Dish + 20° Honeycomb Grid</option>
                <option value="butterfly_8x8_silk">8x8ft Butterfly Diffusion Silk</option>
                <option value="snoot_pinpoint">Conical Snoot (Pinpoint Specular)</option>
                <option value="solid_black_floppy">Solid Black Floppy Flag (Negative Fill)</option>
              </select>
            </div>
            <div class="field-group">
              <label for="lightingRatioSelect" style="font-size: 0.68rem;">Lighting Contrast Ratio</label>
              <select id="lightingRatioSelect" onchange="debounceCompile()" style="font-size: 0.74rem;">
                <option value="default" selected>Default Studio Contrast</option>
                <option value="1:1">1:1 Flat Commercial (High-Key)</option>
                <option value="2:1">2:1 Gentle Subtlety (Catalog)</option>
                <option value="4:1">4:1 Editorial Modeling (Portrait)</option>
                <option value="8:1">8:1 Dramatic Noir Chiaroscuro</option>
                <option value="16:1">16:1 Silhouette Low-Key</option>
              </select>
            </div>
            <div class="field-group">
              <label for="copySpaceSelect" style="font-size: 0.68rem;">Billboard / Ad Copy-Space</label>
              <select id="copySpaceSelect" onchange="debounceCompile()" style="font-size: 0.74rem;">
                <option value="none" selected>None (Centered Layout)</option>
                <option value="left_third">Left Third Negative Space</option>
                <option value="right_third">Right Third Negative Space</option>
                <option value="top_third">Top Third Negative Space (Headline)</option>
                <option value="bottom_third">Bottom Third Negative Space (CTA)</option>
              </select>
            </div>
            <div class="field-group" style="grid-column: span 2;">
              <label for="adSafeZoneSelect" style="font-size: 0.68rem;">Social Platform UI Safe-Zone Framing</label>
              <select id="adSafeZoneSelect" onchange="debounceCompile()" style="font-size: 0.74rem;">
                <option value="none" selected>None / Full Frame Exposure</option>
                <option value="tiktok_reels_9_16">TikTok & Instagram Reels (9:16 — Bottom 20% & Right 15% UI Clearance)</option>
                <option value="instagram_feed_4_5">Instagram Feed (4:5 — 1:1 Center Square Grid Safe Anchor)</option>
                <option value="ecommerce_catalog_1_1">E-Commerce Catalog (1:1 — Clean 10% Margin Padding Buffer)</option>
              </select>
            </div>
          </div>
        </div>
      </div>

      <!-- 06. BODY MORPHOLOGY & VOLUME CALIBRATION -->
      <div class="panel-section">
        <div class="section-header">
          <div class="section-title">06. Body Morphology & Volume Engine</div>
          <div class="section-meta" style="color: var(--accent-amber);">Proportional Volume • Bilateral Asymmetry</div>
        </div>
        <div style="display: flex; flex-direction: column; gap: 0.75rem; margin-top: 0.5rem;">
          <div>
            <label class="field-label" for="bodyVolumeInput">Enlarged Volume Target Regions</label>
            <input type="text" class="text-input" id="bodyVolumeInput" placeholder="e.g. biceps, chest, gut (or leave empty)" oninput="debounceCompile()">
          </div>
          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem;">
            <div>
              <label class="field-label" for="weightLbInput">Target Body Mass (lbs)</label>
              <input type="number" class="text-input" id="weightLbInput" placeholder="e.g. 240" min="0" max="500" oninput="debounceCompile()">
            </div>
            <div style="display: flex; align-items: flex-end;">
              <div style="font-size: 0.68rem; color: var(--text-muted); font-family: var(--font-mono); line-height: 1.3;">
                Locks frame proportionality, soft-tissue gravity compression, and clothing tension.
              </div>
            </div>
          </div>
        </div>
      </div>

      <!-- 07. 4D VOLUMETRIC & PREMIUM MATERIAL ENGINE -->
      <div class="panel-section">
        <div class="section-header">
          <div class="section-title">07. 4D Volumetric & Material Engine</div>
          <div class="section-meta" style="color: var(--accent-cyan);">Contour Rim Light • Dielectric Refraction</div>
        </div>
        <div style="display: flex; flex-direction: column; gap: 0.75rem; margin-top: 0.5rem;">
          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem;">
            <div>
              <label class="field-label" for="materialStyleSelect">Premium Material Finish</label>
              <select class="custom-select" id="materialStyleSelect" onchange="debounceCompile()">
                <option value="none" selected>Default Material Physics</option>
                <option value="glossy_latex">Glossy Latex (High-Contrast Specular Highlights)</option>
                <option value="liquid_glass">Liquid Glass (Subsurface Refraction & Caustics)</option>
                <option value="dielectric_acrylic">Dielectric Acrylic (High Abbe Number Dispersion)</option>
                <option value="brushed_titanium">Brushed Titanium (Anisotropic Reflection)</option>
                <option value="matte_silicone">Matte Silicone (Soft Dermal Sheen)</option>
                <option value="translucent_resin">Translucent Resin (Deep Volumetric Absorption)</option>
                <option value="volumetric_4d">Volumetric 4D (Maximum Tonal Isolation)</option>
              </select>
            </div>
            <div>
              <label class="field-label" for="bgStyleSelect">Background Style</label>
              <select class="custom-select" id="bgStyleSelect" onchange="debounceCompile()">
                <option value="default" selected>Default Scene Background</option>
                <option value="opaque_black_blur">Opaque Softly Blurred Black</option>
                <option value="pure_black_matte">Pure Black Matte Void</option>
                <option value="studio_cyclorama">Studio Infinity Cyclorama</option>
                <option value="negative_void">High-Fashion Negative Void</option>
              </select>
            </div>
          </div>
          <div style="display: flex; gap: 1.25rem; margin-top: 0.2rem; flex-wrap: wrap;">
            <label class="check-item" style="font-weight: 600;">
              <input type="checkbox" id="chkVolumetric4D" onchange="debounceCompile()"> 
              <span>✨ 4D Volumetric Depth & Rim Lighting</span>
            </label>
            <label class="check-item" style="font-weight: 600;">
              <input type="checkbox" id="chkRemoveText" onchange="debounceCompile()"> 
              <span>✂️ Conditional Text Removal</span>
            </label>
          </div>
        </div>
      </div>

      <!-- 08. PRINT-CALIBRATED PREPRESS & EXHIBITION LAB MATRIX -->
      <div class="panel-section">
        <div class="section-header">
          <div class="section-title">08. Exhibition Prepress Matrix</div>
          <div class="section-meta" style="color: var(--accent-rose);">300 PPI • Fine Art Substrates</div>
        </div>
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem; margin-top: 0.5rem;">
          <div>
            <label class="field-label" for="paperProfileSelect">Fine Art Paper Profile</label>
            <select class="custom-select" id="paperProfileSelect" onchange="debounceCompile()">
              <option value="none" selected>Standard Digital Output</option>
              <option value="baryta">Baryta Fine Art (Dmax 2.4, Satin High Dynamic Range)</option>
              <option value="matte_cotton">100% Cotton Rag (Dmax 1.7, Zero Glare Velvet Finish)</option>
              <option value="luster">Premium Luster (Dmax 2.2, Fine Micro-Stipple Texture)</option>
              <option value="glossy">High-Gloss Metallic (Dmax 2.5, Mirror Specular Acutance)</option>
              <option value="canvas">Exhibition Canvas (Woven Matte Texture)</option>
            </select>
          </div>
          <div>
            <label class="field-label" for="printSizeSelect">Exhibition Print Size & Density</label>
            <select class="custom-select" id="printSizeSelect" onchange="debounceCompile()">
              <option value="default" selected>Native Sensor Pixel Grid</option>
              <option value="16x24@300">16" x 24" @ 300 PPI (4800 x 7200 px — Gallery Master)</option>
              <option value="24x36@240">24" x 36" @ 240 PPI (5760 x 8640 px — Museum Large Format)</option>
              <option value="9x12@640">9" x 12" @ 640 PPI (5760 x 7680 px — 8K Precision Proof)</option>
              <option value="20x30@300">20" x 30" @ 300 PPI (6000 x 9000 px — 54MP Exhibition Ultra)</option>
            </select>
          </div>
        </div>
        <div style="margin-top: 0.6rem;">
          <button type="button" class="pill-btn" style="width: 100%; justify-content: center; font-size: 0.7rem; padding: 0.38rem 0.75rem; border-color: rgba(244, 63, 94, 0.45); color: var(--accent-rose);" onclick="openPhotonQCFromPrepress()">
            🎨 Launch PhotonQC LittleCMS2 ICC Soft-Proof, Viewing Distance &amp; Series Cohesion Lab
          </button>
        </div>
      </div>

      <!-- 09. BRUTAL SHARPNESS & QUALITY ENFORCEMENT -->
      <div class="panel-section">
        <div class="section-header">
          <div class="section-title">09. Brutal Sharpness, Safety & Shields</div>
        </div>
        <div style="display: flex; flex-direction: column; gap: 0.5rem; margin-top: 0.2rem;">
          <label class="check-item" style="font-weight: 600;">
            <input type="checkbox" id="chkSharpness" checked onchange="debounceCompile()"> 
            <span>⚡ Brutal Sharpness Protocol (Near-Eye Focus Lock, Iris & Eyelash Acutance, Stability Cues)</span>
          </label>
          <label class="check-item" style="font-weight: 600;">
            <input type="checkbox" id="chkAntiBrand" checked onchange="debounceCompile()"> 
            <span>🚫 Anti-Brand & Anti-Text Shield (Suppresses logos, brand names, typography, and watermarks)</span>
          </label>
          <label class="check-item" style="font-weight: 600;">
            <input type="checkbox" id="chkMaxQuality" checked onchange="debounceCompile()"> 
            <span>💎 12MP / 8K UHD Lossless Bitrate Enforcer (Zero JPEG compression, uncompressed 16-bit raster)</span>
          </label>
          <label class="check-item" style="font-weight: 600; color: var(--accent-cyan);">
            <input type="checkbox" id="chkPolicySafe" onchange="debounceCompile()"> 
            <span>🛡️ Policy-Safe Compliance Layer (Non-destructive safety transform preventing refusal loops)</span>
          </label>
        </div>
      </div>

      <!-- 10. PFEP v1.0 DIAGNOSTIC STRESS PROBES -->
      <div class="panel-section">
        <div class="section-header">
          <div class="section-title">10. PFEP v1.0 Diagnostic Stress Probes</div>
          <div class="section-meta" style="color: var(--accent-cyan);">Hard Identity Gate: 2/2</div>
        </div>
        <div style="margin-top: 0.5rem;">
          <label class="field-label" for="probeSelect">Select Canonical Diagnostic Probe</label>
          <select class="custom-select" id="probeSelect" onchange="debounceCompile()">
            <option value="none" selected>None (Production Rig)</option>
            <option value="master_portrait_lock">01: Master Portrait Lock (Baseline Anchor)</option>
            <option value="outpaint_lens_honest">02: Lens-Honest Outpaint (FOV Lock, No Fisheye)</option>
            <option value="stress_hard_key">03: Hard Key Stress (50-60° Key, Pores in Shadows)</option>
            <option value="stress_cross_polarized">04: Cross-Polarized Skin (Zero Specular Glare, True Subsurface)</option>
            <option value="stress_glasses_reflections">05: Glasses Reflections (Eyes Visible, Plausible Lens Flare)</option>
            <option value="stress_seated_compression">06: Seated Compression (Optical Distance Locked to Standing)</option>
            <option value="stress_standing_compression">07: Standing Compression (Zero Perspective Stretching)</option>
            <option value="stress_background_scale">08: Background Scale Stress (Subject Scale Locked)</option>
            <option value="stress_hair_specular">09: Hair Specular Dynamics (Anisotropic Sheen, No Helmet Gloss)</option>
            <option value="stress_shadow_color">10: Shadow Color Integrity (Warm Melanin, Zero Synthetic Tint)</option>
          </select>
          <div style="font-size: 0.72rem; color: var(--text-muted); font-family: var(--font-mono); margin-top: 0.35rem; line-height: 1.4;">
            8-Axis Scorecard: Identity (0-2), Geometry (0-2), Lighting (0-2), Skin (0-2), Hair (0-2), Optics (0-2), Acutance (0-2), Color (0-2). Pass Rule: Identity == 2 AND Total &ge; 12.
          </div>
        </div>
      </div>

      <!-- 11. EXHIBITION LIGHTING & CLOSED-LOOP OUTPUT CONSTRAINTS -->
      <div class="panel-section">
        <div class="section-header">
          <div class="section-title">11. Exhibition Systems & Closed-Loop Output</div>
          <div class="section-meta" style="color: var(--accent-amber);">500 Lux • TM-30 98 • SHA-256</div>
        </div>
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem; margin-top: 0.5rem;">
          <div>
            <label class="field-label" for="minMbInput">Minimum File Size (MB)</label>
            <input type="number" step="0.5" class="custom-input" id="minMbInput" placeholder="e.g. 35.0" oninput="debounceCompile()">
          </div>
          <div>
            <label class="field-label" for="cctInput">Gallery CCT Kelvin</label>
            <input type="number" class="custom-input" id="cctInput" placeholder="5000" oninput="debounceCompile()">
          </div>
          <div>
            <label class="field-label" for="luxInput">Exhibition Lux</label>
            <input type="number" class="custom-input" id="luxInput" placeholder="500" oninput="debounceCompile()">
          </div>
          <div>
            <label class="field-label" for="criInput">TM-30 / CRI Fidelity</label>
            <input type="number" step="0.5" class="custom-input" id="criInput" placeholder="98.0" oninput="debounceCompile()">
          </div>
          <div>
            <label class="field-label" for="wallSurroundInput">Wall / Surround</label>
            <input type="text" class="custom-input" id="wallSurroundInput" placeholder="Neutral Gray 18%" oninput="debounceCompile()">
          </div>
          <div>
            <label class="field-label" for="galleryZoneInput">Gallery Zone</label>
            <input type="text" class="custom-input" id="galleryZoneInput" placeholder="Zone A - North Wing" oninput="debounceCompile()">
          </div>
        </div>
        <div style="margin-top: 0.5rem;">
          <label class="field-label" for="anchorIdInput">Series Anchor Image ID</label>
          <input type="text" class="custom-input" id="anchorIdInput" placeholder="anchor_portrait_001" oninput="debounceCompile()">
        </div>
        <div style="margin-top: 0.65rem; display: grid; grid-template-columns: 1fr 1fr; gap: 0.45rem;">
          <button type="button" class="pill-btn" style="justify-content: center; font-size: 0.68rem; padding: 0.38rem 0.5rem; border-color: rgba(6, 182, 212, 0.5); color: var(--accent-cyan);" onclick="openPhotonQCModal('evaluate')">
            📊 PhotonQC Perceptual &amp; Gold-Case QC
          </button>
          <button type="button" class="pill-btn" style="justify-content: center; font-size: 0.68rem; padding: 0.38rem 0.5rem; border-color: rgba(139, 92, 246, 0.5); color: #c4b5fd;" onclick="openPhotonQCModal('benchmark')">
            🔬 SR Degradation Benchmark
          </button>
        </div>
      </div>

    </div>


    <!-- RIGHT PANEL: COMPILED TARGET ENGINE OUTPUT -->
    <div class="output-panel">
      <div class="tabs-bar">
        <div class="tabs">
          <button class="tab active" onclick="setTarget('gpt_images')">🤖 GPT Images (ChatGPT)</button>
          <button class="tab" onclick="setTarget('imagen')">♊ Gemini Images (Imagen 3)</button>
          <button class="tab" onclick="setTarget('qwen_image')">🟣 Qwen-Image-2.1-Turbo (Local Metal)</button>
          <button class="tab" onclick="setTarget('firefly')">🔴 Adobe Firefly 5</button>
          <button class="tab" onclick="setTarget('flux_raw')">⚡ FLUX1.1 Ultra Raw</button>
          <button class="tab" onclick="setTarget('runway')">🎬 Runway Gen-4</button>
          <button class="tab" onclick="setTarget('humain')">👤 HUMAIN Image 1</button>
          <button class="tab" onclick="setTarget('midjourney')">⛵ Midjourney (v8.2)</button>
          <button class="tab" onclick="setTarget('flux')">⚡ Flux.1 (Dev/Schnell)</button>
          <button class="tab" onclick="setTarget('sdxl')">🎨 SDXL Dual</button>
          <button class="tab" onclick="setTarget('raw')">📋 Raw Spec Audit</button>
          <button class="tab" onclick="setTarget('json')">📦 JSON All-in-One</button>
        </div>
        <button class="action-btn" onclick="copyPrompt('unified')">
          <svg width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path d="M8 5H6a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2v-1M8 5a2 2 0 002 2h2a2 2 0 002-2M8 5a2 2 0 012-2h2a2 2 0 012 2m0 0h2a2 2 0 012 2v3m2 4H10m0 0l3-3m-3 3l3 3"></path></svg>
          <span>Copy All-in-One Prompt</span>
        </button>
      </div>

      <!-- Compiled All-in-One Prompt Payload (Positive + Anti-Artifact Shield) -->
      <div class="card">
        <div class="card-header">
          <div>
            <span class="card-title">COMPILED ALL-IN-ONE PROMPT PAYLOAD</span>
            <div style="font-size: 0.68rem; color: var(--text-muted); font-family: var(--font-mono); margin-top: 0.2rem;">
              Positive Optical Simulation + Anti-Artifact Shield (Ready for 1-Click Copy & Paste)
            </div>
          </div>
          <div style="display: flex; gap: 0.4rem; align-items: center; flex-wrap: wrap;">
            <label style="display: inline-flex; align-items: center; gap: 0.3rem; font-size: 0.68rem; font-family: var(--font-mono); color: #fcd34d; background: rgba(245, 158, 11, 0.1); border: 1px solid rgba(245, 158, 11, 0.32); padding: 0.2rem 0.5rem; border-radius: 4px; cursor: pointer;" title="Lean Serialization Mode: prunes inactive/null JSON blocks and caps Midjourney/Gemini prompts to concise subject-first order (&lt;60 words for Midjourney)">
              <input type="checkbox" id="chkLeanMode" onchange="compile()" style="accent-color: var(--accent-amber);">
              <span>⚡ Lean Mode (&lt;60w MJ / Pruned JSON)</span>
            </label>
            <span id="promptSizeBadge" style="font-size: 0.68rem; color: var(--text-secondary); font-family: var(--font-mono); background: rgba(148, 163, 184, 0.1); padding: 0.2rem 0.5rem; border-radius: 4px; border: 1px solid rgba(148, 163, 184, 0.25);">-- words</span>
            <span id="fireflyCharBadge" style="display: none; font-size: 0.68rem; color: var(--accent-green); font-family: var(--font-mono); background: rgba(16, 185, 129, 0.12); padding: 0.2rem 0.5rem; border-radius: 4px; border: 1px solid rgba(16, 185, 129, 0.3);">✓ 1,024 CHAR SAFE LOCK</span>
            <span id="targetBadge" style="font-size: 0.7rem; color: var(--accent-cyan); font-family: var(--font-mono); background: rgba(56, 189, 248, 0.1); padding: 0.2rem 0.5rem; border-radius: 4px; border: 1px solid rgba(56, 189, 248, 0.2);">IMAGEN 3 PROSE</span>
          </div>
        </div>
        <div class="prompt-content" id="positiveOutput">Compiling...</div>
        <div style="display: flex; gap: 0.5rem; margin-top: 0.4rem; flex-wrap: wrap; align-items: center;">
          <button class="action-btn" onclick="copyPrompt('unified')" style="font-size: 0.75rem; padding: 0.42rem 0.95rem;">
            <svg width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path d="M8 5H6a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2v-1M8 5a2 2 0 002 2h2a2 2 0 002-2M8 5a2 2 0 012-2h2a2 2 0 012 2m0 0h2a2 2 0 012 2v3m2 4H10m0 0l3-3m-3 3l3 3"></path></svg>
            <span>Copy All-in-One (With Shield)</span>
          </button>
          <button class="action-btn-secondary" onclick="copyPrompt('positive')" title="Copy only the positive optical description without negative tokens">
            <span>Copy Optical Only</span>
          </button>
          <button class="action-btn-shield" onclick="copyPrompt('negative')" title="Copy only the negative artifact suppression tokens">
            <span>Copy Shield Only</span>
          </button>
          <select id="qwenPyramidScaleSelect" title="Post-generation resolution (keep 1X Native to avoid GAN/ESRGAN artifacts; choose 4X only if upscaling small drafts)" style="background: var(--bg-input); border: 1px solid rgba(167, 139, 250, 0.55); color: #ddd6fe; padding: 0.42rem 0.65rem; border-radius: 6px; font-size: 0.72rem; font-family: var(--font-mono); font-weight: 600;">
            <option value="1" selected>1X Native Clean Resolution (Recommended)</option>
            <option value="4">⚡ 4X Pro Camera SR + Skin Retouch (16–21 MP)</option>
          </select>
          <button type="button" onclick="runLocalQwenGeneration()" style="background: linear-gradient(135deg, #8b5cf6 0%, #6d28d9 100%); border: 1px solid rgba(167, 139, 250, 0.6); color: #fff; padding: 0.42rem 0.95rem; border-radius: 6px; font-size: 0.74rem; font-family: var(--font-mono); font-weight: 700; cursor: pointer;" title="Generate this compiled optical prompt locally on your M5 Pro via Qwen-Image-2.1-Turbo Unsloth Q8_0 GGUF (8 steps, cfg_scale=1.0)">
            <span>🟣 Generate Image Locally (Qwen-Image-2.1-Turbo M5 Metal)</span>
          </button>
        </div>
        <div id="localQwenResultBox" style="display: none; margin-top: 0.65rem; padding: 0.7rem; border-radius: 6px; background: rgba(139, 92, 246, 0.08); border: 1px solid rgba(139, 92, 246, 0.35); font-family: var(--font-mono); font-size: 0.73rem;"></div>

        <!-- Local Metal Image-to-Video Studio (Wan2.2-I2V-A14B & LTX-2.3 Audio-Video) -->
        <div style="margin-top: 0.85rem; padding: 0.8rem; border-radius: 8px; background: rgba(6, 182, 212, 0.06); border: 1px solid rgba(6, 182, 212, 0.32);">
          <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.4rem; margin-bottom: 0.55rem;">
            <strong style="color: var(--accent-cyan); font-family: var(--font-mono); font-size: 0.76rem;">🎬 LOCAL IMAGE-TO-VIDEO STUDIO (M5 METAL // 48 GB)</strong>
            <span id="videoEngineStatusBadge" style="font-size: 0.67rem; font-family: var(--font-mono); color: var(--text-muted);">Checking local video models...</span>
          </div>
          <div style="font-size: 0.7rem; color: var(--text-secondary); margin-bottom: 0.55rem; line-height: 1.35;">
            Uses your attached photo (Section 03) as frame 1 + your prompt (Section 02 / Motion cue below). Pick <strong>Wan2.2-I2V 4-Step</strong> (photo required, best subject lock, ~7 min @ 480p) or <strong>LTX-2.3</strong> (synced 48kHz AI audio + 24fps, photo or text-only, ~4 min @ 480p).
          </div>
          <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 0.45rem; margin-bottom: 0.5rem;">
            <div>
              <label style="font-size: 0.64rem; color: var(--text-muted); font-family: var(--font-mono); display: block; margin-bottom: 2px;">VIDEO MODEL ENGINE</label>
              <select id="videoEngineSelect" style="width: 100%; background: var(--bg-input); border: 1px solid var(--border-subtle); color: #fff; padding: 0.38rem 0.5rem; border-radius: 5px; font-size: 0.71rem; font-family: var(--font-mono);">
                <option value="wan22" selected>Wan2.2-I2V 4-Step (Photo Lock • Silent)</option>
                <option value="ltx23">LTX-2.3 22B (Synced AI Audio + 24fps)</option>
              </select>
            </div>
            <div>
              <label style="font-size: 0.64rem; color: var(--text-muted); font-family: var(--font-mono); display: block; margin-bottom: 2px;">RESOLUTION TIER</label>
              <select id="videoQualitySelect" style="width: 100%; background: var(--bg-input); border: 1px solid var(--border-subtle); color: #fff; padding: 0.38rem 0.5rem; border-radius: 5px; font-size: 0.71rem; font-family: var(--font-mono);">
                <option value="fast_480p" selected>Fast 480p (Iteration Speed)</option>
                <option value="hd_720p">HD 720p (Balanced Quality)</option>
                <option value="pro_1080p">Pro 1080p (Base + Sharp 2x Upscale)</option>
              </select>
            </div>
            <div>
              <label style="font-size: 0.64rem; color: var(--text-muted); font-family: var(--font-mono); display: block; margin-bottom: 2px;">ASPECT RATIO (AR)</label>
              <select id="videoAspectSelect" style="width: 100%; background: var(--bg-input); border: 1px solid var(--border-subtle); color: #fff; padding: 0.38rem 0.5rem; border-radius: 5px; font-size: 0.71rem; font-family: var(--font-mono);">
                <option value="auto" selected>Auto (Match Photo AR)</option>
                <option value="follow_03">Follow Section 03 AR</option>
                <option value="16:9">16:9 (Widescreen)</option>
                <option value="9:16">9:16 (Vertical Story / Reels)</option>
                <option value="4:5">4:5 (Portrait)</option>
                <option value="9:11">9:11 (Editorial Portrait)</option>
                <option value="3:4">3:4 (Classic Portrait)</option>
                <option value="1:1">1:1 (Square)</option>
                <option value="3:2">3:2 (35mm Landscape)</option>
                <option value="4:3">4:3 (Medium Format)</option>
                <option value="5:4">5:4 (Large Format)</option>
                <option value="21:9">21:9 (Cinema Scope)</option>
              </select>
            </div>
            <div>
              <label style="font-size: 0.64rem; color: var(--text-muted); font-family: var(--font-mono); display: block; margin-bottom: 2px;">CLIP LENGTH</label>
              <select id="videoDurationSelect" style="width: 100%; background: var(--bg-input); border: 1px solid var(--border-subtle); color: #fff; padding: 0.38rem 0.5rem; border-radius: 5px; font-size: 0.71rem; font-family: var(--font-mono);">
                <option value="3" selected>~3 sec Shot (Fastest • Max Sharpness)</option>
                <option value="5">~5 sec Shot (Max Single-Shot Sharpness)</option>
                <option value="10">~10 sec (2×5s Auto-Chain • Best Long Quality)</option>
                <option value="15">~15 sec (3×5s Auto-Chain • Balanced)</option>
                <option value="20">~20 sec (4×5s Auto-Chain • Long Render)</option>
                <option value="30">~30 sec (6×5s Auto-Chain • Max Render)</option>
              </select>
            </div>
          </div>
          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.45rem; margin-bottom: 0.5rem;">
            <div>
              <label style="font-size: 0.64rem; color: var(--text-muted); font-family: var(--font-mono); display: block; margin-bottom: 2px;">MOTION / AUDIO ACTION CUE (OPTIONAL)</label>
              <input type="text" id="videoMotionInput" placeholder="e.g. waves gently crash, man blinks and turns slightly, slow camera push-in, ocean surf sound" style="width: 100%; background: var(--bg-input); border: 1px solid var(--border-subtle); color: #fff; padding: 0.38rem 0.5rem; border-radius: 5px; font-size: 0.71rem;">
            </div>
            <div style="display: flex; gap: 0.4rem; align-items: flex-end; flex-wrap: wrap;">
              <input type="file" id="videoEndImgInput" accept="image/*" style="display: none;" onchange="uploadVideoEndFrame(event)">
              <input type="file" id="videoAudioFileInput" accept="audio/*" style="display: none;" onchange="uploadVideoAudioFile(event)">
              <label for="videoEndImgInput" class="pill-btn" style="font-size: 0.66rem; padding: 0.38rem 0.6rem; cursor: pointer; border-color: rgba(245, 158, 11, 0.45); color: var(--accent-amber);" title="Optional target closing frame (First-to-Last Frame lock)">🎯 End Frame: <span id="videoEndImgLabel">None</span></label>
              <label for="videoAudioFileInput" class="pill-btn" style="font-size: 0.66rem; padding: 0.38rem 0.6rem; cursor: pointer; border-color: rgba(16, 185, 129, 0.45); color: var(--accent-green);" title="Optional .mp3 / .wav soundtrack or voiceover to mux into MP4">🎵 Custom Audio: <span id="videoAudioLabel">None</span></label>
              <button type="button" onclick="runLocalVideoGeneration()" style="background: linear-gradient(135deg, #06b6d4 0%, #0284c7 100%); border: 1px solid rgba(56, 189, 248, 0.65); color: #fff; padding: 0.42rem 0.9rem; border-radius: 6px; font-size: 0.73rem; font-family: var(--font-mono); font-weight: 700; cursor: pointer;">
                <span>🎬 Generate Video (M5 Metal)</span>
              </button>
            </div>
          </div>
          <div id="localVideoResultBox" style="display: none; margin-top: 0.55rem; padding: 0.65rem; border-radius: 6px; background: rgba(6, 182, 212, 0.08); border: 1px solid rgba(6, 182, 212, 0.35); font-family: var(--font-mono); font-size: 0.72rem;"></div>
        </div>
      </div>

      <!-- Anti-Artifact Shield / Negative Prompt Breakdown -->
      <div class="card">
        <div class="card-header">
          <span class="card-title">Anti-Artifact Negative Shield Breakdown</span>
          <span style="font-size: 0.7rem; color: var(--accent-rose); font-family: var(--font-mono);">ACTIVE SUPPRESSION</span>
        </div>
        <div class="shield-content" id="negativeOutput">Banning plastic skin, computational bokeh, digital sharpening halos...</div>
      </div>

      <!-- 100% Commercial SKU Approval Gate Live Telemetry -->
      <div class="card" id="approvalGateCard" style="display: none; border-color: rgba(245, 158, 11, 0.4); background: rgba(245, 158, 11, 0.03);">
        <div class="card-header">
          <span class="card-title" style="color: var(--accent-amber); display: flex; align-items: center; gap: 0.5rem;">
            <span>🛡️</span> 100% Commercial SKU Approval Gate // 5-Point Forensic Inspection
          </span>
          <span style="font-size: 0.7rem; color: var(--accent-green); font-family: var(--font-mono); font-weight: 700;" id="gateStatusBadge">ALL GATES LOCKED</span>
        </div>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 0.5rem; padding: 0.75rem;" id="gateChecklistContainer">
          <!-- Dynamically populated -->
        </div>
      </div>

      <!-- Biomechanical Hand Precision Gate Live Telemetry -->
      <div class="card" id="handGateCard" style="display: none; border-color: rgba(6, 182, 212, 0.4); background: rgba(6, 182, 212, 0.03);">
        <div class="card-header">
          <span class="card-title" style="color: var(--accent-cyan); display: flex; align-items: center; gap: 0.5rem;">
            <span>🖐️</span> Biomechanical Hand Precision Gate // 5-Point Grip Lock
          </span>
          <span style="font-size: 0.7rem; color: var(--accent-green); font-family: var(--font-mono); font-weight: 700;">ANATOMY LOCKED</span>
        </div>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 0.5rem; padding: 0.75rem;" id="handChecklistContainer">
          <!-- Dynamically populated -->
        </div>
      </div>

      <!-- Cinema Anamorphic Optics & Flare Engine Live Telemetry -->
      <div class="card" id="anamorphicCard" style="display: none; border-color: rgba(168, 85, 247, 0.4); background: rgba(168, 85, 247, 0.03);">
        <div class="card-header">
          <span class="card-title" style="color: #c084fc; display: flex; align-items: center; gap: 0.5rem;">
            <span>🎬</span> Cinema Anamorphic Optics & Flare Engine // Live Telemetry
          </span>
          <span style="font-size: 0.7rem; color: #c084fc; font-family: var(--font-mono); font-weight: 700;">SCOPE RIG ACTIVE</span>
        </div>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 0.5rem; padding: 0.75rem;" id="anamorphicContainer">
          <!-- Dynamically populated -->
        </div>
      </div>

      <!-- Commercial Advertising Suite Live Telemetry -->
      <div class="card" id="advertisingCard" style="display: none; border-color: rgba(245, 158, 11, 0.4); background: rgba(245, 158, 11, 0.03);">
        <div class="card-header">
          <span class="card-title" style="color: var(--accent-amber); display: flex; align-items: center; gap: 0.5rem;">
            <span>📐</span> Commercial Advertising Suite // Light Shaper & Safe-Zone
          </span>
          <span style="font-size: 0.7rem; color: var(--accent-amber); font-family: var(--font-mono); font-weight: 700;">STUDIO RIG LOCKED</span>
        </div>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 0.5rem; padding: 0.75rem;" id="advertisingContainer">
          <!-- Dynamically populated -->
        </div>
      </div>

      <!-- Recommended Parameters & Physical Specs -->
      <div class="specs-grid" id="specsGrid">
        <!-- Dynamically filled -->
      </div>
    </div>
  </div>

  <div class="toast" id="toast">Copied prompt to clipboard!</div>

  <script>
    let activeTarget = 'gpt_images';
    let activeAperture = 'f/2.8';
    let availableProfiles = [];
    let compileTimer = null;
    let refData = null;
    let activeRefMode = 'restore';

    // Lens catalog mapped to camera systems
    const LENS_CATALOG = {
      sony_a1_ii: [
        "Sony FE 85mm F1.4 GM II (SEL85F14GM2) [High Hit-Rate Portrait]",
        "Sony FE 50mm F1.2 GM (SEL50F12GM) [Environmental Micro-Contrast]",
        "Sony FE 135mm F1.8 GM (SEL135F18GM) [Compression Texture Monster]",
        "Sigma 85mm f/1.4 DG DN Art (E-mount Compact Portrait Master)",
        "Sigma 28-70mm f/2.8 DG DN | C (Super-Fast Lightweight Walkaround Zoom)",
        "Tamron 25-200mm f/2.8-5.6 Di III VXD G2 (All-in-One Tele-Travel Hybrid Zoom)"
      ],
      canon_eos_r5_ii: [
        "Canon RF 85mm F1.2L USM (Reference Portrait Prime)",
        "Canon RF 100mm f/2.8L Macro IS USM (1.4x Focus-Stacked Macro)",
        "Canon RF 50mm F1.2L USM (Micro-Contrast & Natural DOF)",
        "Canon RF 135mm F1.8L IS USM (Subject Separation & IS)",
        "Canon RF 28-70mm f/2.8 IS STM (Compact Constant-f/2.8 Weather-Sealed Travel Zoom)",
        "Canon RF 100-400mm f/5.6-8 IS USM (Lightweight 635g Nano USM Wildlife Telephoto)",
        "Canon RF 50mm f/1.8 STM (Featherweight 160g Everyday & Street Prime)"
      ],
      nikon_z9: [
        "NIKKOR Z 600mm f/4 TC VR S @ 840mm f/5.6 (Super-Telephoto Wildlife Compression)",
        "NIKKOR Z 135mm f/1.8 S Plena (Zero Vignetting Texture Monster)",
        "NIKKOR Z 85mm f/1.2 S (Reference Portrait Prime)",
        "NIKKOR Z 50mm f/1.2 S (High-Acutance Standard)",
        "NIKKOR Z 24-70mm f/2.8 S II (Mark II Silky Swift AF Flagship Standard Zoom)",
        "NIKKOR Z 24-120mm f/4 S (All-Rounder Travel & Documentary Zoom)"
      ],
      phase_one_iq4: [
        "Schneider Kreuznach 110mm LS f/2.8 Blue Ring (Portrait Compression & Maximum Resolving Authority)",
        "Schneider Kreuznach 120mm LS f/4 Macro (1:1 Beauty Macro, Lips & Lashes)",
        "Schneider Kreuznach 80mm LS f/2.8 Blue Ring (Standard Reference)",
        "Schneider Kreuznach 55mm LS f/2.8 Blue Ring (Wide Architectural)",
        "Schneider Kreuznach 150mm LS f/3.5 Blue Ring (Tight Portrait)",
        "Schneider Kreuznach 240mm LS f/4.5 (Telephoto Separation)"
      ],
      module_a: [
        "Schneider Kreuznach 110mm LS f/2.8 Blue Ring (Portrait Compression & Maximum Resolving Authority)",
        "Schneider Kreuznach 80mm LS f/2.8 Blue Ring (Standard Reference)",
        "Schneider Kreuznach 120mm LS f/4 Macro (1:1 Beauty Macro)"
      ],
      module_b: [
        "Hasselblad XCD 2.5/90V (Reference Medium Format Portrait Prime)",
        "Hasselblad XCD 55mm f/2.5 V (High-Resolution Normal)",
        "Hasselblad XCD 38mm f/2.5 V (Environmental Wide)"
      ],
      module_c: [
        "Fujinon GF 110mm f/2 R LM WR (Reference 87mm Portrait Prime)",
        "Fujinon GF 80mm f/1.7 R WR (Ultra-Fast Medium Format)",
        "Fujinon GF 55mm f/1.7 R WR (Natural Standard)"
      ],
      hasselblad_h6d: [
        "Hasselblad HC 100mm f/2.2 Portrait Lens (Reference Prime)",
        "Hasselblad HC 50mm f/3.5 II Wide Angle",
        "Hasselblad HC 150mm f/3.2 Telephoto",
        "Hasselblad HC 24mm f/4.8 Ultra-Wide"
      ],
      hasselblad_500cm: [
        "Carl Zeiss Planar T* 80mm f/2.8 CF (Legendary Standard)",
        "Carl Zeiss Distagon T* 50mm f/4 CF (Wide Street & Interior)",
        "Carl Zeiss Sonnar T* 150mm f/4 CF (Classic Portrait)",
        "Carl Zeiss Biogon T* 38mm f/4.5 (Distortion-Free Wide)"
      ],
      pentax_67ii: [
        "SMC Pentax 67 105mm f/2.4 (The Legendary Bokeh King)",
        "SMC Pentax 67 90mm f/2.8 (Crisp Documentary Normal)",
        "SMC Pentax 67 55mm f/4 (Deep Landscape & Interior)",
        "SMC Pentax 67 165mm f/2.8 (Velvety Compression)"
      ],
      linhof_technika_4x5: [
        "Schneider Kreuznach Apo-Symmar 150mm f/5.6 L (Museum Reference)",
        "Rodenstock Grandagon-N 90mm f/4.5 (Extreme Architectural Rise)",
        "Schneider Super-Angulon 72mm f/5.6 XL (Ultra-Wide Interior)",
        "Schneider Apo-Tele-Xenar 250mm f/5.6 (Fine Art Telephoto)"
      ],
      leica_m11: [
        "Leica Summilux-M 35mm f/1.4 ASPH FLE II (Documentary Reference)",
        "Leica Summilux-M 35mm f/1.4 ASPH II (Photojournalism Reference)",
        "Leica Noctilux-M 50mm f/0.95 ASPH (The King of Light)",
        "Leica Noctilux-M 75mm f/1.25 ASPH (Low-Light Portrait Bokeh King)",
        "Leica APO-Summicron-M 50mm f/2 ASPH (Benchmark Optical Acutance)",
        "Leica APO-Summicron-M 90mm f/2 ASPH (Telephoto Benchmark Acutance)",
        "Leica Summicron-M 28mm f/2 ASPH (Environmental Reportage)"
      ],
      leica_m6_analog: [
        "Leica Summilux-M 35mm f/1.4 Pre-ASPH 'Steel Rim'",
        "Leica Summilux-M 35mm f/1.4 ASPH II (Modern Aspherical Optical Purity)",
        "Leica Summicron-M 50mm f/2 Dual-Range (Classic German Micro-Contrast)",
        "Leica APO-Summicron-M 50mm f/2 ASPH (Apochromatic Reference)",
        "Leica Noctilux-M 75mm f/1.25 ASPH (Low-Light Character Prime)",
        "Leica APO-Summicron-M 90mm f/2 ASPH (Analog Telephoto Benchmark)",
        "Leica Summicron-M 28mm f/2 ASPH (Environmental Reportage)",
        "Leica Elmarit-M 28mm f/2.8 (Compact Street)",
        "Leica Tele-Elmarit-M 90mm f/2.8 'Fat Elmarit'"
      ],
      leica_ma_hammertone: [
        "Leica Summilux-M 50mm f/1.4 ASPH Silver Anodized Chrome Edition",
        "Leica APO-Summicron-M 50mm f/2 ASPH Silver Chrome (Benchmark Micro-Contrast)",
        "Leica Summilux-M 35mm f/1.4 Pre-ASPH 'Steel Rim' (Classic Film Character)",
        "Leica Summicron-M 50mm f/2 Dual-Range (Ernst Leitz Mechanical Classic)",
        "Leica Summicron-M 28mm f/2 ASPH (35mm Street & Documentary)"
      ],
      leica_m11p_hammertone: [
        "Leica APO-Summicron-M 50mm f/2 ASPH (60MP Triple-Res Benchmark)",
        "Leica Summilux-M 50mm f/1.4 ASPH Silver Anodized Chrome Edition",
        "Leica Summilux-M 35mm f/1.4 ASPH FLE II (Reportage Coincident-Focus Classic)",
        "Leica Noctilux-M 50mm f/0.95 ASPH (The King of Light)",
        "Leica APO-Summicron-M 90mm f/2 ASPH (Telephoto Micro-Contrast Prime)"
      ],
      arri_alexa_35: [
        "Cooke S4/i 50mm T2.0 Cine Prime ('The Cooke Look')",
        "ARRI Signature Prime 47mm T1.8 (Organic Warm Skin Tones)",
        "Atlas Orion 65mm T2.0 2x Anamorphic Prime (Oval Bokeh & Horizontal Flare)",
        "Angenieux Optimo Ultra 12x Cine Zoom (Feature Film)"
      ],
      fujifilm_gfx100ii: [
        "Fujinon GF 30mm f/5.6 T/S (Perspective-Control Shift Lens)",
        "Fujinon GF 110mm f/2 R LM WR (Reference Portrait Prime)",
        "Fujinon GF 80mm f/1.7 R WR (Ultra-Fast Medium Format)",
        "Fujinon GF 55mm f/1.7 R WR (Natural Standard)",
        "Fujinon GF 250mm f/4 R LM OIS WR (Subject Isolation)"
      ],
      sony_a7r_vi: [
        "Sony FE 85mm F1.4 GM II (SEL85F14GM2) [66.8MP Reference Portrait & Eye-AF Master]",
        "Sony FE 50mm F1.2 GM (SEL50F12GM) [Ultra-High-Resolution Standard & f/1.2 Isolation]",
        "Sony FE 28-70mm F2 GM (SEL2870GM) [Constant f/2.0 Prime-Killer Commercial Zoom]",
        "Sony FE 135mm F1.8 GM (SEL135F18GM) [66.8MP Telephoto Compression & Texture Monster]",
        "Sony FE 24-70mm F2.8 GM II (SEL2470GM2) [Studio, Fashion & Landscape Workhorse]",
        "Sony FE 90mm F2.8 Macro G OSS (SEL90M28G) [1:1 Microscopic Dermal & Horology Macro]",
        "Sony FE 16-35mm F2.8 GM II (SEL1635GM2) [16-Stop Dynamic Range Landscape & Architecture]",
        "Sigma 85mm f/1.4 DG DN Art (66.8MP High-Acuity Compact Portrait Prime)",
        "Sigma 28-70mm f/2.8 DG DN | C (Lightweight Constant-f/2.8 Walkaround)",
        "Tamron 25-200mm f/2.8-5.6 Di III VXD G2 (Single-Lens Expedition Travel Zoom)"
      ],
      sony_a7rv: [
        "Sony FE 90mm f/2.8 Macro G OSS (1:1 Micro-Bench Reproduction)",
        "Sony FE 50mm f/1.2 GM (G-Master Optical Reference)",
        "Sony FE 85mm f/1.4 GM II (Portrait Specialist)",
        "Sony FE 135mm f/1.8 GM (Razor-Sharp Background Dissolution)",
        "Sony FE 24-70mm f/2.8 GM II (Versatile Commercial Standard)",
        "Sigma 85mm f/1.4 DG DN Art (61MP Compact Portrait Prime)",
        "Sigma 28-70mm f/2.8 DG DN | C (Lightweight Constant-f/2.8 Walkaround)",
        "Tamron 25-200mm f/2.8-5.6 Di III VXD G2 (Travel & Outdoor All-in-One Zoom)"
      ],
      sony_fx_series: [
        "Sony FE 50mm f/1.2 GM @ f/2.8 (Venice Cine Sweet Spot)",
        "Sony FE 24-70mm f/2.8 GM II (Versatile Cine Zoom)",
        "Sony FE 85mm f/1.4 GM II (Cinematic Portrait Prime)",
        "Sony FE 135mm f/1.8 GM (Cinematic Separation Prime)",
        "Sony FE 16-35mm f/2.8 GM II (Wide Cine Master)"
      ],
      sony_fx5: [
        "Sony FE 50mm F1.2 GM (SEL50F12GM) [5K 3:2 Open Gate Reference Standard]",
        "Sony FE 28-70mm F2 GM (SEL2870GM) [Constant f/2.0 X-OCN Cinema Workhorse]",
        "Sony FE 35mm F1.4 GM (SEL35F14GM) [Narrative Handheld Environmental Prime]",
        "Sony FE 85mm F1.4 GM II (SEL85F14GM2) [Close-Up Character & Skin Latitude]",
        "Sony FE 24-70mm F2.8 GM II (SEL2470GM2) [Lightweight Compact Gimbal Zoom]",
        "Sigma 28-70mm f/2.8 DG DN | C (Lightweight 470g Silent-AF Gimbal Zoom)",
        "Sigma 85mm f/1.4 DG DN Art (Compact Narrative Portrait Prime)"
      ],
      sony_fx3: [
        "Sony FE 35mm F1.4 GM (SEL35F14GM) [Low-Light ISO 12800 Run-and-Gun Prime]",
        "Sony FE 24-70mm F2.8 GM II (SEL2470GM2) [Compact Gimbal Documentary Zoom]",
        "Sony FE 50mm F1.2 GM (SEL50F12GM) [S-Cinetone Night Exterior Isolation]",
        "Sony FE 16-35mm F2.8 GM II (SEL1635GM2) [Tight Interior Practical Wide]",
        "Sony FE 85mm F1.4 GM II (SEL85F14GM2) [Shallow Intimate Low-Light Portrait]",
        "Sigma 28-70mm f/2.8 DG DN | C (470g Compact Silent-AF Handheld Cinema Zoom)",
        "Sigma 85mm f/1.4 DG DN Art (Compact Low-Light Portrait Prime)",
        "Tamron 25-200mm f/2.8-5.6 Di III VXD G2 (Single-Lens Travel Documentary Zoom)"
      ],
      sony_fx6: [
        "Sony FE 24-70mm F2.8 GM II (SEL2470GM2) [Variable ND Documentary Standard]",
        "Sony FE PZ 28-135mm F4 G OSS (SELP28135G) [Servo Cinema Documentary Zoom]",
        "Sony FE 50mm F1.2 GM (SEL50F12GM) [Electronic ND Daylight Wide-Open Prime]",
        "Sony FE 85mm F1.4 GM II (SEL85F14GM2) [Commercial Interview & Narrative Prime]",
        "Sony FE 16-35mm F2.8 GM II (SEL1635GM2) [Handheld Steadicam Wide]",
        "Sigma 28-70mm f/2.8 DG DN | C (Compact Variable-ND Gimbal Zoom)",
        "Sigma 85mm f/1.4 DG DN Art (Lightweight Documentary Portrait Prime)",
        "Tamron 25-200mm f/2.8-5.6 Di III VXD G2 (All-in-One ENG & Travel Zoom)"
      ],
      sony_fx9: [
        "Sony FE PZ 28-135mm F4 G OSS (SELP28135G) [ENG Shoulder-Mount Servo Zoom]",
        "Sony FE 24-70mm F2.8 GM II (SEL2470GM2) [6K Oversampled Commercial Zoom]",
        "Sony FE 70-200mm F2.8 GM OSS II (SEL70200GM2) [Broadcast Telephoto Compression]",
        "Sony FE 50mm F1.2 GM (SEL50F12GM) [High-Acuity Interview Prime]",
        "Sony FE 135mm F1.8 GM (SEL135F18GM) [Long-Lens Natural Documentary Isolation]"
      ],
      sony_burano: [
        "Cooke S7/i Full Frame Plus 50mm T2.0 Cine Prime (Stabilized PL IBIS)",
        "ARRI Signature Prime 47mm T1.8 (8.6K 16-Bit X-OCN Organic Warmth)",
        "ZEISS Supreme Prime 35mm T1.5 (Architectural Wide Cinema PL)",
        "Atlas Orion 65mm T2.0 2x Anamorphic Prime (Oval Bokeh & Cyan Streak)",
        "Sony FE 50mm F1.2 GM (SEL50F12GM) [E-Mount Fast AF Run-and-Gun]"
      ],
      sony_venice: [
        "Cooke Anamorphic/i Full Frame Plus 50mm T2.3 (1.8x Oval Cine Bokeh)",
        "ZEISS Supreme Prime 50mm T1.5 (6K 3:2 Open Gate Reference Standard)",
        "ARRI Signature Prime 40mm T1.8 (Filmic Highlight Roll-Off)",
        "Panavision Primo 70 65mm T2.0 (Large-Format Theatrical Portraiture)",
        "Sony FE 50mm F1.2 GM (SEL50F12GM) [E-Mount Compact Gimbal Rig]"
      ],
      hasselblad_x2d_ii_100c: [
        "Hasselblad XCD 90mm f/2.5 V (Reference Medium Format Portrait Prime)",
        "Hasselblad XCD 55mm f/2.5 V (High-Resolution Normal)",
        "Hasselblad XCD 38mm f/2.5 V (Environmental Wide)",
        "Hasselblad XCD 135mm f/2.8 with 1.7x Converter"
      ],
      fujifilm_gfx100rf: [
        "Fixed Fujinon 35mm f/4 (28mm equiv., Leaf Shutter — Native Archival)",
        "Fixed Fujinon 35mm f/4 (45mm Digital Crop Mode)",
        "Fixed Fujinon 35mm f/4 (63mm Digital Crop Mode)",
        "Fixed Fujinon 35mm f/4 (80mm Digital Crop Mode)"
      ],
      canon_eos_r1: [
        "Canon RF 85mm F1.2L USM (Reference Portrait & Decisive Action)",
        "Canon RF 70-200mm F2.8L IS USM Z (Action & Sports Master)",
        "Canon RF 400mm F2.8L IS USM (Super-Telephoto Action)",
        "Canon RF 24-70mm F2.8L IS USM (Universal Fast Zoom)",
        "Canon RF 28-70mm f/2.8 IS STM (Lightweight Constant-f/2.8 Backup Standard Zoom)",
        "Canon RF 100-400mm f/5.6-8 IS USM (Featherweight Field Telephoto Zoom)",
        "Canon RF 50mm f/1.8 STM (Compact Low-Profile Documentary Prime)"
      ],
      leica_sl3_p: [
        "Leica APO-Summicron-SL 50mm f/2 ASPH (Apochromatic Benchmark)",
        "Leica APO-Summicron-SL 75mm f/2 ASPH (Portrait Micro-Contrast)",
        "Leica APO-Summicron-SL 90mm f/2 ASPH (Benchmark Telephoto Acutance)",
        "Leica APO-Summicron-SL 35mm f/2 ASPH (Environmental Documentary)",
        "Leica Super-Vario-Elmar-SL 16-35mm f/3.5-4.5 ASPH"
      ],
      leica_q3_43_monochrom: [
        "Leica APO-Summicron 43mm f/2 ASPH (Fixed Apochromatic Normal Prime — 35mm Diagonal)",
        "Leica APO-Summicron 43mm f/2 ASPH @ Macro Mode (26.5cm Close Focus)",
        "Leica APO-Summicron 43mm f/2 ASPH (60mm Crop Mode)",
        "Leica APO-Summicron 43mm f/2 ASPH (75mm Crop Mode)",
        "Leica APO-Summicron 43mm f/2 ASPH (90mm Crop Mode)",
        "Leica APO-Summicron 43mm f/2 ASPH (120mm Crop Mode)"
      ],
      leica_q3_monochrom: [
        "Leica Summilux 28mm f/1.7 ASPH (Fixed Integrated Lens with Macro Mode)",
        "Leica Summilux 28mm f/1.7 ASPH @ Macro Mode (17cm close focus)",
        "Leica Summilux 28mm f/1.7 ASPH (35mm Crop Mode)",
        "Leica Summilux 28mm f/1.7 ASPH (50mm Crop Mode)",
        "Leica Summilux 28mm f/1.7 ASPH (75mm Crop Mode)",
        "Leica Summilux 28mm f/1.7 ASPH (90mm Crop Mode)"
      ],
      panasonic_lumix_s1rii: [
        "Lumix S PRO 50mm f/1.4 Leica-Certified (Ultimate Optical Purity)",
        "Lumix S PRO 85mm f/1.8 (Lightweight Portrait Prime)",
        "Lumix S 100mm f/2.8 Macro (1:1 Micro-Detail Specialist)",
        "Lumix S PRO 24-70mm f/2.8 (Professional Documentary Standard)"
      ],
      leica_sl2: [
        "Leica Summilux-SL 50mm f/1.4 ASPH (Motion-Blur Crowd Reference)",
        "Leica APO-Summicron-SL 35mm f/2 ASPH (Environmental Reportage)",
        "Leica APO-Summicron-SL 75mm f/2 ASPH (Portrait Acutance)",
        "Leica APO-Summicron-SL 90mm f/2 ASPH (Telephoto Acutance)",
        "Leica Super-Vario-Elmar-SL 16-35mm f/3.5-4.5 ASPH (Architectural Street)"
      ],
      imax_msm_9802: [
        "IMAX 65mm Large-Format Prime Lens",
        "IMAX 65mm 50mm T2.8 Motion Picture Lens",
        "IMAX 65mm 80mm T2.8 Motion Picture Lens"
      ],
      arri_alexa_265: [
        "ARRI Rental Prime 65 S 50mm T1.8 (65mm Sensor Vista Prime)",
        "ARRI Rental Prime 65 S 35mm T2.5 (65mm Wide Cinema Vista)",
        "ARRI Rental Prime 65 S 80mm T1.8 (65mm Portrait Compression)"
      ],
      nikon_fm2: [
        "AI-S Nikkor 105mm f/2.5 (Legendary Available-Light Portrait Prime)",
        "AI-S Nikkor 50mm f/1.4 (Classic Mechanical Standard)",
        "AI-S Nikkor 35mm f/2 (Photojournalism Wide)"
      ],
      contax_645: [
        "Carl Zeiss Planar T* 80mm f/2 (Legendary High-Key Medium Format Prime)",
        "Carl Zeiss Distagon T* 45mm f/2.8 (Wide Environmental)",
        "Carl Zeiss Sonnar T* 140mm f/2.8 (Portrait Telephoto)"
      ],
      hasselblad_xpan: [
        "Hasselblad 45mm f/4 for XPan (2.7:1 Panoramic Landscape Standard)",
        "Hasselblad 30mm f/5.6 for XPan (Ultra-Wide 2.7:1 Panoramic)",
        "Hasselblad 90mm f/4 for XPan (Telephoto 2.7:1 Panoramic)"
      ],
      deardorff_8x10: [
        "Schneider Kreuznach Symmar-S 360mm f/6.8 (8x10 Large-Format Portrait Prime)",
        "Rodenstock Apo-Ronar 300mm f/9 (Large-Format Process Acutance)",
        "Goerz Dagor 12-inch (305mm) f/6.8 (Classic Large-Format Tone)"
      ],
      antique_view_8x10: [
        "Uncoated Brass Petzval Lens ~300mm f/3.8 (Swirling Bokeh & Vignette Falloff)",
        "Uncoated Rapid Rectilinear Brass Lens ~350mm f/8 (Wet-Plate Period Standard)"
      ],
      contax_t2: [
        "Carl Zeiss Sonnar T* 38mm f/2.8 (Fixed Titanium Compact Lens)"
      ],
      ricoh_gr_iv: [
        "GR Lens 18.3mm f/2.8 (28mm equivalent Snap Focus Prime)"
      ],
      dji_mavic_4_pro: [
        "Hasselblad 28mm-equivalent f/2.8 Aerial Optics (Nadir Geometry Prime)",
        "Hasselblad 70mm-equivalent Telephoto Aerial Camera",
        "Hasselblad 166mm-equivalent Super-Telephoto Aerial Camera"
      ],
      mamiya_rz67: [
        "Mamiya Sekor Z 140mm f/4.5 Macro (Close-Up Character Portrait Specialist)",
        "Mamiya Sekor Z 110mm f/2.8 (Standard Normal Prime)",
        "Mamiya Sekor Z 65mm f/4 L-A (Wide Environmental)"
      ],
      polaroid_20x24: [
        "Schneider 600mm f/11 for Polaroid 20x24 (Life-Size 1:1 Contact Lens)",
        "Schneider 300mm f/5.6 for Polaroid 20x24 (Environmental Contact Lens)"
      ],
      nikon_z5_ii: [
        "NIKKOR Z 24-70mm f/4 S (Versatile High-Resolution Standard)",
        "NIKKOR Z 50mm f/1.8 S (Benchmark Standard Optical Acutance)",
        "NIKKOR Z 85mm f/1.8 S (Natural Portrait Separation)",
        "NIKKOR Z 24-120mm f/4 S (All-Rounder Travel & Documentary)",
        "NIKKOR Z 40mm f/2 (Compact Everyday Street)",
        "NIKKOR Z 24-70mm f/2.8 S II (Mark II Flagship Constant-f/2.8 S-Line Zoom)"
      ],
      canon_eos_r6_iii: [
        "Canon RF 24-70mm F2.8L IS USM (Universal Fast Standard Zoom)",
        "Canon RF 70-200mm F2.8L IS USM (Dynamic Sports & Action Telephoto)",
        "Canon RF 50mm F1.2L USM (Micro-Contrast & Natural DOF)",
        "Canon RF 85mm F1.2L USM (Reference Portrait Prime)",
        "Canon RF 24-105mm F4L IS USM (All-Rounder Event & Documentary)",
        "Canon RF 28-70mm f/2.8 IS STM (Compact Constant-f/2.8 Everyday & Travel Zoom)",
        "Canon RF 100-400mm f/5.6-8 IS USM (Lightweight Nano USM Telephoto Zoom)",
        "Canon RF 50mm f/1.8 STM (Ultra-Compact Nifty-Fifty Walkaround Prime)"
      ],
      sony_a7c_ii: [
        "Sony FE 40mm F2.5 G (SEL40F25G Compact Street Prime)",
        "Sony FE 24-50mm F2.8 G (SEL2450G Lightweight Fast Standard Zoom)",
        "Sony FE 50mm F2.5 G (SEL50F25G Compact Normal Prime)",
        "Sony FE 24mm F2.8 G (SEL24F28G Compact Environmental Wide)",
        "Sony FE 85mm F1.8 (SEL85F18 Lightweight Portrait Separation Prime)",
        "Sony FE 20-70mm F4 G (SEL2070G Ultra-Wide-to-Portrait Travel Zoom)",
        "Sigma 28-70mm f/2.8 DG DN | C (470g Compact Constant-f/2.8 Standard Zoom)",
        "Sigma 85mm f/1.4 DG DN Art (Compact Low-Light Portrait Prime)",
        "Tamron 25-200mm f/2.8-5.6 Di III VXD G2 (25mm-Wide All-in-One Travel Zoom)"
      ],
      nikon_d850: [
        "AF-S NIKKOR 105mm f/1.4E ED (Reference 3D Hi-Fi Portrait & Editorial Prime)",
        "AF-S NIKKOR 14-24mm f/2.8G ED (Legendary Ultra-Wide Landscape & Architecture Zoom)",
        "AF-S NIKKOR 24-70mm f/2.8E ED VR (Flagship Wedding & Commercial Workhorse Zoom)",
        "AF-S NIKKOR 70-200mm f/2.8E FL ED VR (Fluorite Sports, Action & Telephoto Portrait Zoom)",
        "AF-S NIKKOR 85mm f/1.4G (Nano Crystal Coat Classic Portrait Prime)",
        "AF-S NIKKOR 500mm f/5.6E PF ED VR (Phase Fresnel Wildlife & Birding Super-Telephoto)",
        "PC NIKKOR 19mm f/4E ED Tilt-Shift (Zero-Keystone Architectural Perspective Control)"
      ],
      nikon_d500: [
        "AF-S NIKKOR 500mm f/5.6E PF ED VR (750mm equivalent Phase Fresnel Action & Wildlife Prime)",
        "AF-S DX NIKKOR 16-80mm f/2.8-4E ED VR (24-120mm equivalent Nano Crystal Coat Flagship DX Zoom)",
        "AF-S NIKKOR 70-200mm f/2.8E FL ED VR (105-300mm equivalent High-Speed Sports Telephoto)",
        "AF-S NIKKOR 300mm f/4E PF ED VR (450mm equivalent Handheld Birding & Action Prime)"
      ],
      nikon_d780: [
        "AF-S NIKKOR 24-120mm f/4G ED VR (Versatile FX All-Rounder Constant-Aperture Zoom)",
        "AF-S NIKKOR 50mm f/1.4G (Classic Full-Frame Standard Available-Light Prime)",
        "AF-S NIKKOR 85mm f/1.8G (Lightweight Full-Frame Portrait Separation Prime)",
        "AF-S NIKKOR 20mm f/1.8G ED (Wide Environmental & Astrophotography Long-Exposure Prime)"
      ],
      nikon_d3500: [
        "AF-S DX NIKKOR 35mm f/1.8G (52.5mm equivalent Fast Normal Everyday Prime)",
        "AF-P DX NIKKOR 18-55mm f/3.5-5.6G VR (27-82.5mm equivalent Compact Walkaround Zoom)",
        "AF-P DX NIKKOR 70-300mm f/4.5-6.3G ED VR (105-450mm equivalent Compact Telephoto Zoom)"
      ],
      canon_eos_5d_iv: [
        "Canon EF 85mm f/1.4L IS USM (Reference Professional Portrait & Editorial Prime)",
        "Canon EF 24-70mm f/2.8L II USM (Industry-Standard Commercial & Wedding Zoom)",
        "Canon EF 50mm f/1.2L USM (Signature Warm Character & Shallow DOF Standard Prime)",
        "Canon EF 70-200mm f/2.8L IS III USM (Flagship Event & Telephoto Compression Zoom)",
        "Canon EF 35mm f/1.4L II USM (Blue Spectrum Refractive Reportage Prime)"
      ],
      canon_eos_5d_iii: [
        "Canon EF 50mm f/1.2L USM (Classic Editorial & Wedding Character Prime)",
        "Canon EF 85mm f/1.2L II USM (Legendary Dreamy Bokeh Portrait King)",
        "Canon EF 24-70mm f/2.8L II USM (Workhorse Reportage & Event Zoom)",
        "Canon EF 135mm f/2L USM (Velvety Telephoto Portrait Compression Prime)"
      ],
      canon_eos_90d: [
        "Canon EF-S 17-55mm f/2.8 IS USM (27-88mm equivalent Constant-Aperture Enthusiast Zoom)",
        "Canon EF 100-400mm f/4.5-5.6L IS II USM (160-640mm equivalent High-Density Wildlife Telephoto)",
        "Canon EF-S 24mm f/2.8 STM (38mm equivalent Compact Street Pancake Prime)",
        "Canon EF 85mm f/1.8 USM (136mm equivalent Tight Portrait Telephoto)"
      ],
      canon_eos_850d: [
        "Canon EF-S 18-135mm f/3.5-5.6 IS USM (29-216mm equivalent Nano USM All-in-One Travel Zoom)",
        "Canon EF-S 10-18mm f/4.5-5.6 IS STM (16-29mm equivalent Ultra-Wide Architectural Travel Zoom)",
        "Canon EF-S 24mm f/2.8 STM (38mm equivalent Featherweight Travel Walkaround Prime)"
      ],
      canon_eos_250d: [
        "Canon EF 50mm f/1.8 STM (80mm equivalent Fast Portrait & Everyday Prime)",
        "Canon EF-S 18-55mm f/4-5.6 IS STM (29-88mm equivalent Ultra-Compact Kit Zoom)",
        "Canon EF-S 24mm f/2.8 STM (38mm equivalent Pocketable Street Pancake Prime)"
      ],
      pentax_k1_ii: [
        "HD PENTAX-D FA* 50mm F1.4 SDM AW (Star-Series Weather-Sealed Reference Prime)",
        "HD PENTAX-D FA* 85mm F1.4 ED SDM AW (Star-Series Portrait & Micro-Contrast Master)",
        "HD PENTAX-FA 77mm f/1.8 Limited (Legendary Hand-Machined Aluminum Portrait Prime)",
        "HD PENTAX-D FA 15-30mm F2.8 ED SDM WR (Weather-Sealed Landscape & AstroTracer Ultra-Wide)",
        "HD PENTAX-D FA 24-70mm F2.8 ED SDM WR (Rugged Expedition Full-Frame Standard Zoom)"
      ],
      nikon_z50_ii: [
        "NIKKOR Z DX 24mm f/1.7 (36mm equivalent Fast Prime)",
        "NIKKOR Z DX 16-50mm f/3.5-6.3 VR (Ultra-Compact Pancake Zoom)",
        "NIKKOR Z 28mm f/2.8 SE (42mm equivalent Heritage Prime)",
        "NIKKOR Z DX 12-28mm f/3.5-5.6 PZ VR (Ultra-Wide Travel & Vlog Zoom)",
        "NIKKOR Z DX 50-250mm f/4.5-6.3 VR (Telephoto Action & Detail)",
        "NIKKOR Z 24-70mm f/2.8 S II (Mark II Flagship Constant-f/2.8 S-Line Zoom, 36-105mm equiv.)",
        "NIKKOR Z 24-120mm f/4 S (All-Rounder Travel & Documentary Zoom, 36-180mm equiv.)"
      ],
      sony_a6700: [
        "Sigma 18-50mm f/2.8 DC DN | C (E-mount, 27-75mm equivalent — #1 Bestseller in Japan)",
        "Sony E 16-55mm F2.8 G (SEL1655G Constant-f/2.8 APS-C G Zoom)",
        "Sigma 28-70mm f/2.8 DG DN | C (FE-mount, 42-105mm equiv. Compact Constant-f/2.8 Zoom)",
        "Sigma 85mm f/1.4 DG DN Art (FE-mount, 127.5mm equiv. Low-Light Portrait Prime)",
        "Tamron 25-200mm f/2.8-5.6 Di III VXD G2 (FE-mount, 37.5-300mm equiv. Travel Zoom)",
        "Sony FE 35mm F1.4 GM (SEL35F14GM, 52.5mm equiv. Standard Prime)"
      ],
      sony_fx30: [
        "Sigma 18-50mm f/2.8 DC DN | C (E-mount, 27-75mm equiv. Compact Super 35 Cinema Zoom)",
        "Sony E 16-55mm F2.8 G (SEL1655G Super 35 Constant-f/2.8 Cine Zoom)",
        "Sony E PZ 10-20mm F4 G (SELP1020G Internal Power-Zoom Gimbal Wide)",
        "Sigma 28-70mm f/2.8 DG DN | C (FE-mount, 42-105mm equiv. Standard Cinema Zoom)",
        "Sigma 85mm f/1.4 DG DN Art (FE-mount, 127.5mm equiv. Telephoto Cinema Portrait Prime)",
        "Tamron 25-200mm f/2.8-5.6 Di III VXD G2 (FE-mount Documentary Reach Zoom)"
      ],
      sony_a9_iii: [
        "Sony FE 50mm F1.2 GM (SEL50F12GM Reference High-Speed Prime)",
        "Sony FE 70-200mm F2.8 GM OSS II (SEL70200GM2 120fps Sports & Action Zoom)",
        "Sony FE 300mm F2.8 GM OSS (SEL300F28GM Featherweight Sports Prime)",
        "Sigma 85mm f/1.4 DG DN Art (Compact Low-Light Portrait Prime)",
        "Sigma 28-70mm f/2.8 DG DN | C (470g Compact Constant-f/2.8 Standard Zoom)",
        "Tamron 25-200mm f/2.8-5.6 Di III VXD G2 (All-in-One Travel & Sideline Zoom)"
      ],
      sony_a7_v: [
        "Sigma 28-70mm f/2.8 DG DN | C (470g Compact Constant-f/2.8 Standard Zoom)",
        "Sony FE 24-70mm F2.8 GM II (SEL2470GM2 Flagship Pro Standard Zoom)",
        "Sigma 85mm f/1.4 DG DN Art (Compact Low-Light Portrait Prime)",
        "Sony FE 50mm F1.4 GM (SEL50F14GM Compact Master Standard Prime)",
        "Sony FE 35mm F1.4 GM (SEL35F14GM Natural Environmental Storytelling)",
        "Tamron 25-200mm f/2.8-5.6 Di III VXD G2 (25mm-Wide All-in-One Travel Zoom)"
      ],
      sony_a7cr: [
        "Sigma 85mm f/1.4 DG DN Art (Compact High-Res Portrait Prime)",
        "Sony FE 40mm F2.5 G (SEL40F25G Ultra-Compact Street Prime)",
        "Sigma 28-70mm f/2.8 DG DN | C (470g Compact Constant-f/2.8 Standard Zoom)",
        "Sony FE 24-70mm F2.8 GM II (SEL2470GM2 Flagship Standard Zoom)",
        "Tamron 25-200mm f/2.8-5.6 Di III VXD G2 (25mm-Wide Travel Superzoom)"
      ],
      canon_eos_r7: [
        "Sigma 18-50mm f/2.8 DC DN | C (RF mount, 29-80mm equivalent APS-C Standard Zoom)",
        "Canon RF-S 18-150mm F3.5-6.3 IS STM (29-240mm equiv. Compact Travel Zoom)",
        "Canon RF 28-70mm f/2.8 IS STM (45-112mm equiv. Weather-Sealed Constant-f/2.8 Zoom)",
        "Canon RF 100-400mm f/5.6-8 IS USM (160-640mm equiv. Handheld Wildlife Reach)",
        "Canon RF 50mm f/1.8 STM (80mm equiv. Ultra-Compact Portrait Prime)",
        "Canon RF 85mm F1.2L USM (136mm equiv. Reference Telephoto Portrait Prime)"
      ],
      canon_eos_r3: [
        "Canon RF 28-70mm F2L USM (Iconic Constant-f/2.0 Medium-Format-Look Standard Zoom)",
        "Canon RF 85mm F1.2L USM (Reference Professional Portrait Prime)",
        "Canon RF 24-70mm F2.8L IS USM (Flagship Commercial & Reportage Standard Zoom)",
        "Canon RF 135mm F1.8L IS USM (Stabilized Telephoto Editorial Portrait Prime)",
        "Canon RF 28-70mm f/2.8 IS STM (Lightweight Constant-f/2.8 Everyday & Travel Zoom)",
        "Canon RF 100-400mm f/5.6-8 IS USM (Lightweight Nano USM Telephoto Zoom)",
        "Canon RF 50mm f/1.8 STM (Ultra-Compact Nifty-Fifty Walkaround Prime)"
      ],
      canon_eos_r5_c: [
        "Canon RF 28-70mm f/2.8 IS STM (Compact Constant-f/2.8 Gimbal & Hybrid Zoom)",
        "Canon RF 24-70mm F2.8L IS USM (Pro 8K Cinema & Stills Standard Zoom)",
        "Canon RF 50mm F1.2L USM (Micro-Contrast & Lush Low-Light Prime)",
        "Canon RF 35mm F1.4L VCM (Voice Coil Cinema & Stills Wide Prime)",
        "Canon RF 85mm F1.2L USM (Reference Portrait & Hero Close-Up Prime)",
        "Canon RF 100-400mm f/5.6-8 IS USM (Lightweight Telephoto Reach)",
        "Canon RF 50mm f/1.8 STM (Ultra-Compact Nifty-Fifty Prime)"
      ],
      canon_eos_c80: [
        "Canon RF 24-70mm F2.8L IS USM (Cinema Production Workhorse Zoom)",
        "Canon RF 28-70mm F2L USM (Fast Constant-f/2.0 Cinema Zoom)",
        "Canon RF 35mm F1.4L VCM (De-Clicked Iris Cinema & Documentary Prime)",
        "Canon RF 28-70mm f/2.8 IS STM (Lightweight Handheld Rig Standard Zoom)",
        "Canon RF 100-400mm f/5.6-8 IS USM (Lightweight Telephoto Reach)",
        "Canon RF 50mm f/1.8 STM (Ultra-Compact Nifty-Fifty Prime)"
      ],
      nikon_z8: [
        "NIKKOR Z 24-70mm f/2.8 S II (Mark II Flagship Constant-f/2.8 S-Line Zoom)",
        "NIKKOR Z 24-120mm f/4 S (All-Rounder Travel & Commercial Zoom)",
        "NIKKOR Z 85mm f/1.2 S (Ultra-Creamy S-Line Portrait Flagship)",
        "NIKKOR Z 135mm f/1.8 S Plena (Zero-Vignetting Circular Bokeh Master)",
        "NIKKOR Z 50mm f/1.2 S (Reference S-Line Standard Prime)",
        "NIKKOR Z 70-200mm f/2.8 VR S (Flagship Telephoto Sports & Portrait Zoom)"
      ],
      nikon_z6_iii: [
        "NIKKOR Z 24-120mm f/4 S (All-Rounder Travel & Documentary S-Line Zoom)",
        "NIKKOR Z 24-70mm f/2.8 S II (Mark II Flagship Constant-f/2.8 S-Line Zoom)",
        "NIKKOR Z 50mm f/1.8 S (Tack-Sharp S-Line Standard Prime)",
        "NIKKOR Z 85mm f/1.8 S (Clean S-Line Portrait Prime)",
        "NIKKOR Z 35mm f/1.4 (Available-Light Street & Cinema Prime)",
        "NIKKOR Z 70-200mm f/2.8 VR S (Telephoto Action & Compression Zoom)"
      ],
      nikon_zf: [
        "NIKKOR Z 40mm f/2 SE (Special Edition Classic Heritage Street Prime)",
        "NIKKOR Z 24-120mm f/4 S (Versatile S-Line Travel & Documentary Zoom)",
        "NIKKOR Z 24-70mm f/2.8 S II (Mark II Flagship Constant-f/2.8 S-Line Zoom)",
        "NIKKOR Z 50mm f/1.2 S (Reference S-Line Standard Prime)",
        "NIKKOR Z 85mm f/1.8 S (Lightweight Portrait Prime)",
        "NIKKOR Z 26mm f/2.8 (Ultra-Slim FX Street Pancake Prime)"
      ],
      om_system_om3: [
        "M.Zuiko Digital ED 17mm f/1.8 II (34mm equivalent Compact Weather-Sealed Street Prime)",
        "M.Zuiko Digital ED 17mm f/1.2 PRO (34mm equivalent Feathered Bokeh Street Flagship)",
        "M.Zuiko Digital ED 25mm f/1.2 PRO (50mm equivalent Reference Normal Documentary Prime)",
        "M.Zuiko Digital ED 45mm f/1.2 PRO (90mm equivalent Portrait & Subject Separation Prime)",
        "M.Zuiko Digital ED 12-40mm f/2.8 PRO II (24-80mm equivalent Weatherproof Standard)"
      ],
      canon_powershot_g7x_iii: [
        "Integrated 8.8-36.8mm f/1.8-2.8 IS Lens @ 24mm f/1.8 equiv (Fast Wide Snapshot)",
        "Integrated 8.8-36.8mm f/1.8-2.8 IS Lens @ 50mm f/2.5 equiv (Documentary Standard)",
        "Integrated 8.8-36.8mm f/1.8-2.8 IS Lens @ 85mm f/2.8 equiv (Intimate Portrait)",
        "Integrated 8.8-36.8mm f/1.8-2.8 IS Lens @ 100mm f/2.8 equiv with Built-in ND (Close-Up Macro)"
      ],
      fujifilm_x_e5: [
        "FUJINON XF 27mm f/2.8 R WR (41mm equivalent Pancake Street Prime)",
        "FUJINON XF 23mm f/2 R WR (35mm equivalent Reportage Prime)",
        "FUJINON XF 35mm f/1.4 R (53mm equivalent Classic Character Prime)",
        "FUJINON XF 56mm f/1.2 R WR (85mm equivalent Portrait Separation)",
        "FUJINON XF 18-55mm f/2.8-4 R LM OIS (Versatile Walkaround Standard)"
      ],
      om_system_om5_ii: [
        "M.Zuiko Digital ED 12-40mm f/2.8 PRO II (24-80mm equivalent Weatherproof Standard)",
        "M.Zuiko Digital ED 20mm f/1.4 PRO (40mm equivalent Compact High-Speed Outdoor Prime)",
        "M.Zuiko Digital ED 60mm f/2.8 Macro (120mm equivalent 1:1 Extreme Detail Macro)",
        "M.Zuiko Digital ED 40-150mm f/4.0 PRO (80-300mm equivalent Compact Telephoto)",
        "M.Zuiko Digital ED 8-25mm f/4.0 PRO (16-50mm equivalent Ultra-Wide Expedition Zoom)"
      ],
      panasonic_lumix_g97: [
        "Leica DG Vario-Elmarit 12-60mm f/2.8-4.0 ASPH POWER O.I.S. (24-120mm equivalent Travel Standard)",
        "Leica DG Summilux 25mm f/1.4 II ASPH (50mm equivalent Tactile Natural Prime)",
        "Leica DG Nocticron 42.5mm f/1.2 ASPH POWER O.I.S. (85mm equivalent Legendary Portrait Prime)",
        "Lumix G 20mm f/1.7 II ASPH (40mm equivalent Pancake Street Prime)",
        "Lumix G Vario 14-140mm f/3.5-5.6 II ASPH POWER O.I.S. (All-in-One Documentary Zoom)"
      ]
    };

    // =========================================================================
    // CALIBRATED CAMERA & LENS RIG PRESETS (Organized by Camera System & Optics)
    // =========================================================================
    const CAMERA_PRESETS = {
      // 0. Verified Medium Format Photographic Signatures (Tri-Signature Suite)
      cam_module_a_phase_one_110mm: {
        profile: "phase_one_iq4",
        lens: "Schneider Kreuznach 110mm LS f/2.8 Blue Ring",
        aperture: "f/8.0",
        subject: "Bespoke Savile Row tailor measuring a client, tactile wool tweed weave, individual thread fibers, chalk markings, and dimensional micro-relief",
        framing: "three-quarter editorial body portrait",
        environment: "Mayfair tailoring atelier with dark mahogany fitting stalls, cutting shears, and soft natural directional window strobe",
        wardrobe: "charcoal wool flannel three-piece suit with mother-of-pearl buttons",
        mood: "Module A resolving authority, 151MP BSI medium format precision, authentic epidermal skin texture and unyielding textile weave",
        timeWeather: "auto",
        lighting: "strobe_para",
        filmStock: "digital_raw",
        aspectRatio: "4:5",
        universalMediumFormatOverride: true
      },
      cam_module_b_hasselblad_90v: {
        profile: "hasselblad_x2d_ii_100c",
        lens: "Hasselblad XCD 2.5/90V",
        aperture: "f/5.6",
        subject: "Ballet dancer seated in repose by limestone arched window, nuanced porcelain skin tones, satin ribbons, and luminous specular highlights",
        framing: "full-body editorial portrait",
        environment: "historic rehearsal hall with sunlit lime-washed stone walls and aged oak herringbone floor",
        wardrobe: "silk tulle rehearsal wrap and pink satin pointe shoes",
        mood: "Module B tonal realism, 100MP HNCS 16-bit color depth, luminous highlight roll-off, and deep chromatically intact shadow modeling",
        timeWeather: "golden_hour",
        lighting: "golden_hour",
        filmStock: "digital_raw",
        aspectRatio: "4:5",
        universalMediumFormatOverride: true
      },
      cam_module_c_fujifilm_110mm: {
        profile: "fujifilm_gfx100ii",
        lens: "Fujinon GF 110mm f/2 R LM WR",
        aperture: "f/5.6",
        subject: "High-fashion model standing poised in structured architectural overcoat, natural 87mm perspective compression and crisp focal-plane eyelashes",
        framing: "three-quarter body fashion portrait",
        environment: "brutalist minimalist concrete pavilion with soft directional daylight and subtle negative fill",
        wardrobe: "structural camel cashmere double-breasted overcoat and ivory silk scarf",
        mood: "Module C portrait precision, 102MP CMOS II HS resolving power, 87mm-equivalent compression, and proportional anatomy without telephoto flattening",
        timeWeather: "overcast",
        lighting: "window_daylight",
        filmStock: "classic_chrome",
        aspectRatio: "4:5",
        universalMediumFormatOverride: true
      },

      // 1. Medium Format Commercial Titans (100MP–150MP)
      cam_phase_one_iq4_still: {
        profile: "phase_one_iq4",
        lens: "Schneider Kreuznach 80mm LS f/2.8 Blue Ring",
        aperture: "f/8.0",
        subject: "Fine art museum curator in tailored charcoal wool suit examining a classical marble bust, high tactile micro-relief and chisel marks",
        framing: "three-quarter museum gallery portrait",
        environment: "neoclassical museum rotunda with soaring limestone walls and diffuse high clerestory light",
        wardrobe: "bespoke charcoal three-piece suit with silk pocket square",
        mood: "timeless archival reverence, museum-grade 150MP resolution",
        timeWeather: "overcast",
        lighting: "architectural_skylight",
        filmStock: "digital_raw",
        aspectRatio: "4:5",
        paperProfile: "baryta",
        printSize: "16x24@300"
      },
      cam_phase_one_iq4_arch: {
        profile: "phase_one_iq4",
        lens: "Schneider Kreuznach 55mm LS f/2.8 Blue Ring",
        aperture: "f/8.0",
        subject: "Architect leaning over a monolithic drafting table reviewing hand-drawn blueprints and raw concrete scale models",
        framing: "wide environmental architectural portrait",
        environment: "brutalist board-formed concrete library pavilion with high clerestory windows",
        wardrobe: "charcoal fine-knit merino turtleneck and tailored trousers",
        mood: "austere, contemplative, intellectual focus",
        timeWeather: "overcast",
        lighting: "architectural_skylight",
        filmStock: "digital_raw",
        aspectRatio: "16:9"
      },
      cam_phase_one_iq4_macro_beauty: {
        profile: "phase_one_iq4",
        lens: "Schneider Kreuznach 120mm LS f/4 Macro",
        aperture: "f/11",
        subject: "medium format 1:1 macro beauty photograph, extreme close-up of lips and eyelashes, stopped down for depth, razor-sharp pore-level micro-detail, fine vellus hair and lash tips, high-resolution studio clarity, shot on Phase One IQ4 with Schneider 120mm macro",
        framing: "extreme macro iris and skin detail portrait",
        environment: "clean neutral studio environment with precision directional key strobe",
        wardrobe: "none",
        mood: "150MP Trichromatic macro purity, unyielding epidermal micro-detail, authentic lip vermilion borders and individual lash fibers",
        timeWeather: "auto",
        lighting: "strobe_para",
        filmStock: "digital_raw",
        aspectRatio: "4:5",
        skinLighting: "raking_hard_key"
      },
      cam_hasselblad_h6d_para: {
        profile: "hasselblad_h6d",
        lens: "Hasselblad HC 100mm f/2.2 Portrait Lens",
        aperture: "f/4.0",
        subject: "Haute couture fashion model in structural pleated ivory silk gown with razor-sharp gaze",
        framing: "full-length architectural fashion portrait",
        environment: "pristine white infinity cove photo studio with subtle floor reflections",
        wardrobe: "sculptural pleated raw ivory silk architectural dress",
        mood: "avant-garde, pristine luxury, crystalline micro-contrast",
        timeWeather: "auto",
        lighting: "strobe_para",
        filmStock: "portra_160",
        aspectRatio: "4:5"
      },
      cam_hasselblad_x2d_hncs: {
        profile: "hasselblad_x2d_ii_100c",
        lens: "Hasselblad XCD 90mm f/2.5 V",
        aperture: "f/2.5",
        subject: "Equestrian trainer standing beside a dark thoroughbred in sunlit stone courtyard, tactile leather reins and tweed textures",
        framing: "three-quarter outdoor editorial portrait",
        environment: "historic limestone stables courtyard with sun-warmed cobblestones and horse brasses",
        wardrobe: "tailored olive tweed field jacket and leather riding boots",
        mood: "refined heritage, HNCS 16-bit organic skin tones and tactile micro-relief",
        timeWeather: "golden_hour",
        lighting: "golden_hour",
        filmStock: "digital_raw",
        aspectRatio: "4:5"
      },
      cam_fujifilm_gfx100ii_reala: {
        profile: "fujifilm_gfx100ii",
        lens: "Fujinon GF 110mm f/2 R LM WR",
        aperture: "f/2.8",
        subject: "Master stone sculptor covered in fine marble dust on muscular forearms, chisel resting on Carrara relief",
        framing: "three-quarter artisanal portrait",
        environment: "historic Carrara limestone atelier with half-carved sculptures and raking morning sunbeams",
        wardrobe: "heavy indigo canvas workshirt and stained leather apron",
        mood: "intense concentration, raw craftsmanship, 102MP tonal graduation",
        timeWeather: "morning_fog",
        lighting: "window_daylight",
        filmStock: "classic_chrome",
        aspectRatio: "4:5"
      },
      cam_fujifilm_gfx100ii_ts: {
        profile: "fujifilm_gfx100ii",
        lens: "Fujinon GF 30mm f/5.6 T/S",
        aperture: "f/8.0",
        subject: "medium format architectural photograph, 24mm-equivalent wide view, perspective-corrected with a shift lens so every vertical line stays parallel, level camera, deep focus front to back, high micro-detail, shot on Fujifilm GFX 100 II with GF 30mm T/S",
        framing: "wide environmental architectural interior",
        environment: "contemporary concrete museum interior with soaring vertical lines, smooth limestone flooring, and diffused clerestory illumination",
        wardrobe: "none",
        mood: "perspective-corrected shift lens acutance, zero vertical keystoning, edge-to-edge optical fidelity",
        timeWeather: "overcast",
        lighting: "architectural_skylight",
        filmStock: "digital_raw",
        aspectRatio: "4:3"
      },
      cam_fujifilm_gfx100rf_street: {
        profile: "fujifilm_gfx100rf",
        lens: "Fixed Fujinon 35mm f/4 (28mm equiv., Leaf Shutter — Native Archival)",
        aperture: "f/5.6",
        subject: "Documentary photographer standing watchful on rain-slicked city crossing, camera resting at hip",
        framing: "environmental street portrait",
        environment: "rain-soaked European pedestrian plaza with historic stone facades and reflections",
        wardrobe: "charcoal waxed cotton coat and leather boots",
        mood: "fixed-lens medium format acutance, zero optical distortion, archival realism",
        timeWeather: "rainy_wet",
        lighting: "window_daylight",
        filmStock: "classic_chrome",
        aspectRatio: "4:3"
      },

      // 2. Leica Rangefinders & Precision Optics
      cam_leica_m11_reportage: {
        profile: "leica_m11",
        lens: "Leica Summilux-M 35mm f/1.4 ASPH FLE II",
        aperture: "f/2.8",
        subject: "Pedestrian walking past an outdoor cafe terrace, holding an espresso cup",
        framing: "three-quarter street editorial portrait",
        environment: "wet cobblestone Paris street in Saint-Germain, limestone Haussmann facade in background",
        wardrobe: "tailored navy wool trench coat and gray cashmere scarf",
        mood: "effortless, contemplative, authentic Parisian elegance",
        timeWeather: "overcast",
        cityVibe: "paris",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_leica_m11_noctilux: {
        profile: "leica_m11",
        lens: "Leica Noctilux-M 50mm f/0.95 ASPH",
        aperture: "f/1.4",
        subject: "Jazz pianist paused at grand piano keys in intimate low-lit lounge, glistening lacquer reflections",
        framing: "tight atmospheric portrait with razor-thin depth of field",
        environment: "intimate jazz club with warm amber filament wall sconces and dark velvet curtains",
        wardrobe: "crisp white unbuttoned collar shirt and dark wool vest",
        mood: "The King of Light, dreamy subject isolation, luminous specular falloff",
        timeWeather: "night_city",
        lighting: "tungsten_candle",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_leica_ma_hammertone_film: {
        profile: "leica_ma_hammertone",
        lens: "Leica Summilux-M 50mm f/1.4 ASPH Silver Anodized Chrome Edition",
        aperture: "f/2.8",
        subject: "Clockmaker inspecting brass pocket-watch escapement at sunlit oak workbench in classic German workshop",
        framing: "intimate medium environmental artisan portrait",
        environment: "minimalist historic studio bench with diffused window light, loupe, and brushed steel tools",
        wardrobe: "charcoal wool waistcoat over crisp off-white cotton shirt with rolled sleeves",
        mood: "Leica M-A Hammertone Special Edition (£5,700) pure mechanical 35mm analogue film discipline, 1960s M-D heritage finish, honest silver halide grain and timeless micro-contrast",
        timeWeather: "overcast",
        lighting: "window_daylight",
        filmStock: "portra_400",
        aspectRatio: "3:2"
      },
      cam_leica_m11p_hammertone_digital: {
        profile: "leica_m11p_hammertone",
        lens: "Leica APO-Summicron-M 50mm f/2 ASPH (60MP Triple-Res Benchmark)",
        aperture: "f/2.8",
        subject: "Architectural curator examining cast concrete stair geometry inside quiet modernist gallery at afternoon light",
        framing: "three-quarter rangefinder editorial portrait",
        environment: "minimalist concrete gallery atrium with clean geometric shadows and warm oak handrail",
        wardrobe: "tailored heather-gray cashmere turtleneck and matte slate trousers",
        mood: "Leica M11-P Hammertone Special Edition (£8,500) 60MP/36MP/18MP Triple Resolution RAW clarity, coincident-image rangefinder precision, 1960s M-D Hammertone heritage craft",
        timeWeather: "overcast",
        lighting: "architectural_skylight",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_leica_m6_analog_trix: {
        profile: "leica_m6_analog",
        lens: "Leica Summicron-M 50mm f/2 Dual-Range",
        aperture: "f/2.0",
        subject: "City commuter under umbrella standing by crosswalk, raindrops caught in light",
        framing: "medium close-up street documentary portrait",
        environment: "narrow rain-soaked Shinjuku alley with glowing neon signs and reflective puddles",
        wardrobe: "dark oversized trench coat with glistening raindrops on shoulders",
        mood: "authentic 35mm silver halide grain, gritty timeless Magnum photojournalism",
        timeWeather: "rainy_wet",
        cityVibe: "tokyo",
        lighting: "tungsten_candle",
        filmStock: "tri_x_400",
        aspectRatio: "3:2"
      },
      cam_leica_m6_cinestill_800t: {
        profile: "leica_m6_analog",
        lens: "Leica Summilux-M 35mm f/1.4 Pre-ASPH 'Steel Rim'",
        aperture: "f/1.4",
        subject: "35mm color film photograph at night, 35mm lens wide open, tungsten-balanced negative, red-orange halation glowing around every light source, visible film grain, tungsten and neon light sources in frame, shot on Leica M6 with CineStill 800T",
        framing: "medium close-up street documentary portrait",
        environment: "rain-soaked Tokyo neon alleyway with glowing signs, wet reflective asphalt, and tungsten streetlamps",
        wardrobe: "weathered dark leather coat with raindrops glistening",
        mood: "authentic CineStill 800T remjet-removed red halation, 3200K tungsten balance, organic silver halide grain",
        timeWeather: "night_city",
        lighting: "neon",
        filmStock: "cinestill_800t",
        aspectRatio: "3:2"
      },
      cam_leica_q3_43_monochrom: {
        profile: "leica_q3_43_monochrom",
        lens: "Leica APO-Summicron 43mm f/2 ASPH",
        aperture: "f/2.0",
        subject: "Low-light black-and-white portrait of a weathered stage actor seated beside a frosted window at dusk, crisp natural skin pores, unretouched facial lines, and quiet gaze",
        framing: "natural 43mm-diagonal three-quarter monochrome portrait",
        environment: "dim historic rehearsal room lit solely by fading twilight through tall wooden windowpanes",
        wardrobe: "heavy dark wool turtleneck sweater",
        mood: "filterless 60.3MP pure-luminance tonal depth, +1 stop low-light SNR cleanliness, and zero highlight halos",
        timeWeather: "blue_hour",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_leica_q3_monochrom: {
        profile: "leica_q3_monochrom",
        lens: "Leica Summilux 28mm f/1.7 ASPH",
        aperture: "f/2.8",
        subject: "Portrait of veteran silversmith with deep character wrinkles and intense focused gaze at jeweler bench",
        framing: "intimate environmental craftsman portrait",
        environment: "antique goldsmith workshop with scattered burins, silver wire, and raking north skylight",
        wardrobe: "charcoal linen apron over textured gray work shirt",
        mood: "zero Color Filter Array, uncompromised pure luminance micro-contrast, obsidian black to specular white",
        timeWeather: "overcast",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_leica_sl2_motion_blur: {
        profile: "leica_sl2",
        lens: "Leica Summilux-SL 50mm f/1.4 ASPH",
        aperture: "f/2.8",
        subject: "Stationary traveler standing serenely still and tack-sharp at eye level while rushing crowd blurs around them",
        framing: "wide environmental transit hall portrait",
        environment: "grand European railway station concourse with streaming commuters in multi-directional motion blur trails",
        wardrobe: "tailored camel wool coat and leather weekender bag",
        mood: "calm center of gravity amidst swirling urban momentum, slow shutter motion-blur aesthetic",
        timeWeather: "overcast",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_leica_sl3_p_apo: {
        profile: "leica_sl3_p",
        lens: "Leica APO-Summicron-SL 50mm f/2 ASPH",
        aperture: "f/2.0",
        subject: "Foreign correspondent standing on rain-spattered hotel balcony reviewing investigative notes",
        framing: "three-quarter documentary portrait",
        environment: "European capital city skyline under stormy twilight sky, wet railings and distant city lights",
        wardrobe: "dark navy waterproof shell over fine charcoal sweater",
        mood: "apochromatic optical acutance, zero chromatic aberration, foreign dispatch reportage tonal depth",
        timeWeather: "blue_hour",
        lighting: "blue_hour",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_leica_sl3_p_apo_90mm: {
        profile: "leica_sl3_p",
        lens: "Leica APO-Summicron-SL 90mm f/2 ASPH",
        aperture: "f/2.0",
        subject: "Editorial telephoto portrait of an architect standing thoughtfully on concrete observation cantilever overlooking misty cityscape",
        framing: "tight telephoto editorial portrait with tack-sharp facial feature compression",
        environment: "brutalist concrete museum terrace with low fog drifting over city below",
        wardrobe: "tailored charcoal wool turtleneck and minimalist steel-frame spectacles",
        mood: "apochromatic telephoto benchmark acutance, razor-sharp eyelashes, buttery optical background dissolution",
        timeWeather: "overcast",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "4:5"
      },
      cam_leica_m11_noctilux_75mm: {
        profile: "leica_m11",
        lens: "Leica Noctilux-M 75mm f/1.25 ASPH",
        aperture: "f/1.25",
        subject: "Intimate low-light portrait of a cellist resting chin on instrument during evening rehearsal intermission",
        framing: "tight atmospheric portrait with ultra-shallow depth of field and velvety bokeh discs",
        environment: "amber-lit chamber hall with polished parquet flooring and dark velvet acoustic curtains",
        wardrobe: "black silk evening shirt with open collar",
        mood: "The King of Light telephoto, breathtaking subject isolation, creamy specular highlight roll-off",
        timeWeather: "night_city",
        lighting: "tungsten_candle",
        filmStock: "digital_raw",
        aspectRatio: "4:5"
      },
      cam_leica_m11_summicron_90mm: {
        profile: "leica_m11",
        lens: "Leica APO-Summicron-M 90mm f/2 ASPH",
        aperture: "f/2.8",
        subject: "Street flaneur walking across rain-slicked boulevard in evening twilight, reflected neon in puddles",
        framing: "telephoto street portrait with compressed perspective",
        environment: "rain-swept European boulevard with limestone Haussmann facades and warm bistro glows",
        wardrobe: "navy cashmere overcoat and dark wool scarf",
        mood: "telephoto street compression, tack-sharp focal plane, classic Magnum reportage acutance",
        timeWeather: "rainy_wet",
        lighting: "blue_hour",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_leica_m11_summicron_apo_50mm: {
        profile: "leica_m11",
        lens: "Leica APO-Summicron-M 50mm f/2 ASPH",
        aperture: "f/2.8",
        subject: "Master watchmaker examining balance assembly through loupe in warm timber atelier",
        framing: "medium-close documentary portrait with extreme micro-contrast",
        environment: "artisan horology bench with brass gears, precision tweezers, and north-facing diffused skylight",
        wardrobe: "natural oatmeal linen shirt with rolled sleeves",
        mood: "benchmark German optical micro-contrast, crisp tactile edge separation, authentic rangefinder acutance",
        timeWeather: "window_daylight",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_leica_m11_summilux_35mm_asph_ii: {
        profile: "leica_m11",
        lens: "Leica Summilux-M 35mm f/1.4 ASPH II",
        aperture: "f/2.0",
        subject: "Documentary photojournalist holding vintage field journal at sidewalk cafe table",
        framing: "classic environmental 35mm rangefinder portrait",
        environment: "historic Latin Quarter cafe terrace with limestone facades and morning espresso steam",
        wardrobe: "olive waxed field jacket over dark charcoal knit",
        mood: "legendary 35mm reportage character, authentic micro-contrast, zero optical distortion",
        timeWeather: "morning_golden",
        lighting: "golden_hour",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },

      // 3. Wildlife & Extreme Telephoto Systems
      cam_nikon_z9_tele_wildlife: {
        profile: "nikon_z9",
        lens: "NIKKOR Z 600mm f/4 TC VR S @ 840mm f/5.6",
        aperture: "f/5.6",
        subject: "super-telephoto wildlife photograph at 840mm, strong perspective compression, subject isolated against smooth blur, fast shutter freezing motion, full-frame clarity, shot on Nikon Z 9 with NIKKOR Z 600mm TC",
        framing: "telephoto wildlife portrait",
        environment: "subarctic tundra bluff with dry blowing snow and distant muted mountain horizon",
        wardrobe: "none",
        mood: "840mm extreme perspective compression, instantaneous action motion freeze, creamy background dissolution",
        timeWeather: "overcast",
        lighting: "window_daylight",
        shutter: "sync_1600",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_nikon_z9_plena: {
        profile: "nikon_z9",
        lens: "NIKKOR Z 135mm f/1.8 S Plena (Zero Vignetting Texture Monster)",
        aperture: "f/1.8",
        subject: "Cellist seated in deep concentration during rehearsal, natural window backlight rimming hair",
        framing: "medium seated performance portrait",
        environment: "wood-paneled concert hall chamber with warm timber acoustic baffles",
        wardrobe: "dark tailored charcoal wool suit",
        mood: "Plena zero-vignetting edge-to-edge circular bokeh, velvety separation, tack-sharp cello strings",
        timeWeather: "window_daylight",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "4:5"
      },

      // 4. Hollywood Cinema & 65mm Motion Picture
      cam_imax_msm_9802_bw: {
        profile: "imax_msm_9802",
        lens: "IMAX 65mm Large-Format Prime Lens",
        aperture: "f/4.0",
        subject: "black-and-white 65mm large-format motion picture film frame, monumental close-up of a face, extremely fine grain, rich silver tonal range, shot on IMAX 65mm film with Kodak Double-X",
        framing: "monumental close-up portrait",
        environment: "stark dramatic studio setting with deep shadow falloff and single high-intensity key light",
        wardrobe: "textured dark wool high-collar coat",
        mood: "15-perf 65mm horizontal motion picture film grandeur, immense IMAX negative scale, Kodak Double-X 5222 silver tonal latitude",
        timeWeather: "night_city",
        lighting: "rembrandt_key",
        filmStock: "tri_x_400",
        aspectRatio: "4:3"
      },
      cam_arri_alexa_265_vista: {
        profile: "arri_alexa_265",
        lens: "ARRI Rental Prime 65 S 50mm T1.8",
        aperture: "f/2.8",
        subject: "large-format 65mm digital cinema frame, vast wide vista with immense detail, clean low-noise image, gentle highlight roll-off, natural film-like color, shallow depth of field despite the wide view, shot on ARRI ALEXA 265",
        framing: "wide environmental cinematic vista",
        environment: "sweeping rugged mountain plateau under dramatic cinematic sky with low raking clouds and golden horizon",
        wardrobe: "weathered expedition parka with fur-lined hood",
        mood: "65mm digital cinema grandeur, 15 stops dynamic range, gentle organic highlight roll-off",
        timeWeather: "golden_hour",
        lighting: "golden_hour",
        filmStock: "arri_logc4",
        aspectRatio: "21:9"
      },
      cam_arri_alexa_35_cooke: {
        profile: "arri_alexa_35",
        lens: "Cooke S4/i 50mm T2.0 Cine Prime ('The Cooke Look')",
        aperture: "f/2.0",
        subject: "Detective seated at corner booth of dim speakeasy holding tumbler, intense focused gaze",
        framing: "cinematic medium close-up",
        environment: "speakeasy cocktail lounge with warm amber backlighting, mahogany, and brass accents",
        wardrobe: "vintage weathered leather bomber jacket over open-collar dark shirt",
        mood: "The Cooke Look, 17 stops dynamic range, organic LogC4 highlight roll-off",
        timeWeather: "night_city",
        lighting: "rembrandt_key",
        filmStock: "arri_logc4",
        aspectRatio: "21:9"
      },
      cam_arri_alexa_35_anamorphic: {
        profile: "arri_alexa_35",
        lens: "Atlas Orion 65mm T2.0 2x Anamorphic Prime (Oval Bokeh & Horizontal Flare)",
        aperture: "f/2.0",
        subject: "Cinematic operative standing on wet rain-slicked city avenue, intense focused stillness",
        framing: "widescreen medium cinematic shot",
        environment: "rain-soaked neon district with reflective wet asphalt and vertical anamorphic light streaks",
        wardrobe: "dark distressed tactical trench coat",
        mood: "2.0x horizontal optical squeeze, 2:1 vertical oval bokeh, cyan streak flares",
        timeWeather: "rainy_wet",
        cityVibe: "tokyo",
        lighting: "neon",
        filmStock: "arri_logc4",
        aspectRatio: "21:9",
        anamorphic: true,
        squeeze: "2.0x",
        streakFlare: "cyan_blue",
        irisBlades: "14_blade_circular"
      },
      cam_sony_fx_venice_noir: {
        profile: "sony_fx_series",
        lens: "Sony FE 50mm f/1.2 GM @ f/2.8 (Venice Cine Sweet Spot)",
        aperture: "f/2.8",
        subject: "Jazz saxophonist performing under single warm tungsten pool of light on dark club stage",
        framing: "medium performance shot with deep shadows",
        environment: "intimate cellar jazz club with brick arches, subtle haze, and warm spotlight",
        wardrobe: "midnight blue velvet blazer and unbuttoned silk shirt",
        mood: "Sony VENICE 2 color science, S-Cinetone organic skin rendering, 180-degree cinema shutter cadence",
        timeWeather: "night_city",
        lighting: "tungsten_candle",
        filmStock: "digital_raw",
        aspectRatio: "16:9"
      },
      cam_sony_fx5_open_gate: {
        profile: "sony_fx5",
        lens: "Sony FE 50mm F1.2 GM (SEL50F12GM) [5K 3:2 Open Gate Reference Standard]",
        aperture: "f/2.8",
        subject: "Lead actor in tailored wool overcoat pausing beneath glass transit canopy at dusk, calm focused expression",
        framing: "medium cinema narrative close-up with natural 3:2 open gate headroom",
        environment: "wet European granite station plaza at blue hour with warm sodium platform lamps reflecting in puddles",
        wardrobe: "charcoal wool overcoat over fine knit turtleneck",
        mood: "Sony FX5 5K 3:2 Open Gate 16-bit X-OCN latitude, Triple Base ISO shadow cleanliness, Netflix-mastered S-Cinetone roll-off",
        timeWeather: "night_city",
        lighting: "tungsten_candle",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_sony_fx3_lowlight: {
        profile: "sony_fx3",
        lens: "Sony FE 35mm F1.4 GM (SEL35F14GM) [Low-Light ISO 12800 Run-and-Gun Prime]",
        aperture: "f/2.0",
        subject: "Nocturnal courier leaning beside flickering neon signage on quiet rain-dampened backstreet",
        framing: "intimate handheld full-frame documentary medium shot",
        environment: "narrow backstreet lit solely by warm shopfront lanterns and damp neon reflections at midnight",
        wardrobe: "matte nylon field jacket with subtle rain droplets",
        mood: "Sony FX3 Dual Base ISO 12800 clean Exmor R low-light shadow floor, S-Cinetone organic skin, 180-degree motion cadence",
        timeWeather: "rainy_wet",
        cityVibe: "tokyo",
        lighting: "tungsten_candle",
        filmStock: "digital_raw",
        aspectRatio: "16:9"
      },
      cam_sony_fx6_docu_nd: {
        profile: "sony_fx6",
        lens: "Sony FE 24-70mm F2.8 GM II (SEL2470GM2) [Variable ND Documentary Standard]",
        aperture: "f/2.8",
        subject: "Marine architect inspecting wooden boat hull in sunlit harbor yard, weathered sun-lined hands and authentic gaze",
        framing: "documentary three-quarter environmental portrait",
        environment: "working coastal boatyard in harsh afternoon sun with bright timber shavings and deep hangar shade behind",
        wardrobe: "washed indigo chambray work shirt and canvas apron",
        mood: "Sony FX6 Electronic Variable ND daylight f/2.8 shallow depth, 15+ stops S-Log3 highlight retention, S-Cinetone documentary realism",
        timeWeather: "golden_hour",
        lighting: "golden_hour",
        filmStock: "digital_raw",
        aspectRatio: "16:9"
      },
      cam_sony_fx9_6k_oversample: {
        profile: "sony_fx9",
        lens: "Sony FE PZ 28-135mm F4 G OSS (SELP28135G) [ENG Shoulder-Mount Servo Zoom]",
        aperture: "f/4.0",
        subject: "Orchestra conductor standing backstage beside velvet curtain before opening downbeat, poised stillness",
        framing: "broadcast-cinema medium portrait with structured shoulders",
        environment: "historic concert hall wings lit by warm stage spill and soft overhead worklights",
        wardrobe: "tailored black evening tailcoat and crisp white pique wing collar",
        mood: "Sony FX9 6K oversampled moire-free textile fidelity, Dual Base ISO 800/4000, S-Cinetone dignified tonal balance",
        timeWeather: "overcast",
        lighting: "rembrandt_key",
        filmStock: "digital_raw",
        aspectRatio: "16:9"
      },
      cam_sony_burano_pl_ibis: {
        profile: "sony_burano",
        lens: "Cooke S7/i Full Frame Plus 50mm T2.0 Cine Prime (Stabilized PL IBIS)",
        aperture: "f/2.0",
        subject: "Sculptor standing in dusty limestone workshop wiping brow in raking clerestory sunlight",
        framing: "widescreen theatrical character close-up",
        environment: "high-ceilinged stone studio filled with floating dust motes and monumental carved marble fragments",
        wardrobe: "dust-dusted heavy linen smock with rolled sleeves",
        mood: "Sony BURANO 8.6K 16-bit X-OCN 16-stop highlight latitude, PL-mount IBIS optical character, painterly S-Gamut3.Cine graduation",
        timeWeather: "golden_hour",
        lighting: "window_daylight",
        filmStock: "arri_logc4",
        aspectRatio: "21:9"
      },
      cam_sony_venice_6k_anamorphic: {
        profile: "sony_venice",
        lens: "Cooke Anamorphic/i Full Frame Plus 50mm T2.3 (1.8x Oval Cine Bokeh)",
        aperture: "f/2.3",
        subject: "Night detective checking vintage chronograph beneath hazy streetlamp on quiet cobblestone avenue",
        framing: "widescreen theatrical medium shot with horizontal oval bokeh",
        environment: "foggy late-night European boulevard with warm tungsten streetlamps and wet stone reflections",
        wardrobe: "tailored slate trench coat and leather gloves",
        mood: "Sony VENICE 6K 36x24mm Open Gate Dual Base ISO 500/2500 richness, internal mechanical ND purity, filmic 16-bit X-OCN shadow roll-off",
        timeWeather: "night_city",
        lighting: "tungsten_candle",
        filmStock: "digital_raw",
        aspectRatio: "21:9",
        anamorphic: true,
        squeeze: "1.8x",
        streakFlare: "warm_amber",
        irisBlades: "11_blade_circular"
      },

      // 5. Analog Sheet Film, Large & Medium Formats
      cam_nikon_fm2_kodachrome: {
        profile: "nikon_fm2",
        lens: "AI-S Nikkor 105mm f/2.5",
        aperture: "f/2.8",
        subject: "35mm color slide film portrait, 105mm lens, natural available light from one soft side source, saturated deep reds and greens, dense rich shadows, fine slide-film grain, shot on Nikon FM2 with Kodachrome 64",
        framing: "tight head and shoulders portrait",
        environment: "weathered earthen doorway with soft natural light entering from one side and deep shadows behind",
        wardrobe: "vibrant red and green woven textile head wrap with weathered frayed edges",
        mood: "legendary slide film color saturation, punchy contrast, dense shadow depth, mechanical SLR acutance",
        timeWeather: "overcast",
        lighting: "window_daylight",
        filmStock: "provia_100f",
        aspectRatio: "3:2"
      },
      cam_contax_645_wedding: {
        profile: "contax_645",
        lens: "Carl Zeiss Planar T* 80mm f/2",
        aperture: "f/2.0",
        subject: "medium format color film photograph, 80mm lens wide open at f/2, extremely shallow depth of field, overexposed one stop for bright airy high-key tones, soft pastel color, creamy background blur, shot on Contax 645 with Fuji Pro 400H",
        framing: "three-quarter fine art portrait",
        environment: "sun-drenched open garden meadow with soft backlight filtering through olive branches",
        wardrobe: "delicate embroidered ivory lace gown with trailing silk veil",
        mood: "airy high-key wedding fine art, luminescent pastel greens and creamy highlights, Carl Zeiss Planar f/2 spherical dissolution",
        timeWeather: "golden_hour",
        lighting: "golden_hour",
        filmStock: "portra_400",
        aspectRatio: "4:3"
      },
      cam_hasselblad_xpan_panorama: {
        profile: "hasselblad_xpan",
        lens: "Hasselblad 45mm f/4 for XPan",
        aperture: "f/8.0",
        subject: "35mm film panoramic photograph in an ultra-wide 2.7:1 frame, full-width negative not a crop, even corner-to-corner sharpness, natural film color and grain, shot on Hasselblad XPan",
        framing: "ultra-wide panoramic landscape",
        environment: "remote Nordic coastal shoreline with wet black volcanic sand, sea stacks, and breaking white surf",
        wardrobe: "yellow waxed fisherman raincoat",
        mood: "authentic 24x65mm dual-format panoramic negative, cinematic 2.7:1 geometry, uncropped optical breadth",
        timeWeather: "overcast",
        lighting: "window_daylight",
        filmStock: "classic_chrome",
        aspectRatio: "21:9"
      },
      cam_deardorff_8x10_portrait: {
        profile: "deardorff_8x10",
        lens: "Schneider Kreuznach Symmar-S 360mm f/6.8",
        aperture: "f/11",
        subject: "large-format 8x10 black-and-white portrait, frontal composition, extreme detail in skin/hair/clothing, black film edge border visible, soft even natural light, plain seamless white backdrop, shot on a Deardorff 8x10 with Tri-X",
        framing: "monumental full-torso frontal portrait",
        environment: "open shade outdoor studio with plain seamless white paper backdrop and black negative fill flags",
        wardrobe: "heavy dark denim work jacket and distressed work shirt",
        mood: "monumental 8x10 contact sharpness, raw human topography, archival silver gelatin tonality, authentic black film border",
        timeWeather: "overcast",
        lighting: "window_daylight",
        filmStock: "tri_x_400",
        aspectRatio: "4:5"
      },
      cam_antique_view_8x10_collodion: {
        profile: "antique_view_8x10",
        lens: "Uncoated Brass Petzval Lens ~300mm f/3.8",
        aperture: "f/3.8",
        subject: "wet-plate collodion photograph on glass, antique uncoated lens with soft uneven focus and dark vignetting, silver-toned monochrome, chemical pour marks and streaks at the plate edges, brooding atmosphere, made with an antique 8x10 camera and wet-plate collodion",
        framing: "intimate gothic headshot portrait",
        environment: "dark nineteenth-century parlor with heavy drapery and dusty ambient daylight",
        wardrobe: "high-neck Victorian black lace collar and dark tailored velvet frock coat",
        mood: "authentic wet-plate ambrotype, silver collodion emulsion pour artifacts, swirling Petzval field curvature, brooding haunting stillness",
        timeWeather: "overcast",
        lighting: "window_daylight",
        filmStock: "tri_x_400",
        aspectRatio: "4:5"
      },
      cam_linhof_4x5_architectural: {
        profile: "linhof_technika_4x5",
        lens: "Schneider Kreuznach Apo-Symmar 150mm f/5.6 L (Museum Reference)",
        aperture: "f/11",
        subject: "Museum director standing gracefully in grand central gallery flanked by classical sculptures",
        framing: "full-length architectural fashion portrait",
        environment: "soaring neoclassical museum rotunda with polished marble floor and fluted columns",
        wardrobe: "bespoke charcoal three-piece suit with silk tie",
        mood: "Scheimpflug optical plane alignment, zero vertical keystoning, Kodak Ektar 100 resolution",
        timeWeather: "overcast",
        lighting: "architectural_skylight",
        filmStock: "portra_160",
        aspectRatio: "4:5"
      },
      cam_linhof_4x5_desert: {
        profile: "linhof_technika_4x5",
        lens: "Rodenstock Grandagon-N 90mm f/4.5 (Extreme Architectural Rise)",
        aperture: "f/16",
        subject: "Explorer standing at canyon rim looking into the vast expanse of red sandstone",
        framing: "wide environmental cinematic frame",
        environment: "red sandstone canyon rim with deep geological strata and distant desert haze",
        wardrobe: "khaki canvas safari jacket and wide-brim felt hat",
        mood: "monumental scale, ancient earth, sheet film micro-acutance, adventurous stillness",
        timeWeather: "noon_sun",
        lighting: "golden_hour",
        filmStock: "provia_100f",
        aspectRatio: "4:5"
      },
      cam_pentax_67_bokeh_king: {
        profile: "pentax_67ii",
        lens: "SMC Pentax 67 105mm f/2.4 (The Legendary Bokeh King)",
        aperture: "f/2.4",
        subject: "Person standing amidst wild sea grass with evening wind blowing through hair",
        framing: "three-quarter editorial portrait",
        environment: "coastal sand dunes leading to an open ocean beach at low tide",
        wardrobe: "chunky cream cable-knit wool sweater and weathered denim",
        mood: "The Legendary Bokeh King, medium format 6x7 negative depth, velvety background melt",
        timeWeather: "golden_hour",
        lighting: "golden_hour",
        filmStock: "portra_400",
        aspectRatio: "4:5"
      },
      cam_pentax_67_cotswolds: {
        profile: "pentax_67ii",
        lens: "SMC Pentax 67 90mm f/2.8 (Crisp Documentary Normal)",
        aperture: "f/2.8",
        subject: "Botanist gathering garden roses into a wicker basket beside weathered stone wall",
        framing: "three-quarter editorial portrait",
        environment: "English country stone cottage garden overflowing with climbing roses and delphiniums",
        wardrobe: "waxed cotton jacket and sage linen dress",
        mood: "pastoral, romantic, gentle morning tranquility, organic Portra color palette",
        timeWeather: "overcast",
        lighting: "window_daylight",
        filmStock: "portra_160",
        aspectRatio: "4:5"
      },
      cam_hasselblad_500cm_zeiss: {
        profile: "hasselblad_500cm",
        lens: "Carl Zeiss Planar T* 80mm f/2.8 CF (Legendary Standard)",
        aperture: "f/4.0",
        subject: "Winemaker inspecting grape clusters in late summer light along vineyard terrace",
        framing: "square medium format environmental portrait",
        environment: "sun-drenched Tuscan vineyard on rolling hills with cypress trees in background",
        wardrobe: "rustic chambray shirt and dirt-stained leather work gloves",
        mood: "Zeiss Planar micro-contrast, square 6x6 medium format discipline, sun-drenched Tuscany",
        timeWeather: "golden_hour",
        cityVibe: "mediterranean",
        lighting: "golden_hour",
        filmStock: "portra_400",
        aspectRatio: "1:1"
      },

      // 6. Iconic Compacts & Street Documentary
      cam_contax_t2_candid: {
        profile: "contax_t2",
        lens: "Carl Zeiss Sonnar T* 38mm f/2.8",
        aperture: "f/2.8",
        subject: "35mm point-and-shoot film snapshot, bright flash-lit subject falling off into a dark background, crisp contrast, casual candid framing, film grain, harsh direct on-camera flash at night, shot on Contax T2",
        framing: "spontaneous candid party portrait",
        environment: "dimly lit loft party after-hours with dark background falloff",
        wardrobe: "black leather jacket and silver hoop earrings",
        mood: "authentic late-night direct flash snapshot, Zeiss Sonnar contrast, instant pop aesthetic",
        timeWeather: "night_city",
        lighting: "hard_flash",
        filmStock: "portra_400",
        aspectRatio: "3:2"
      },
      cam_ricoh_gr_iv_street: {
        profile: "ricoh_gr_iv",
        lens: "GR Lens 18.3mm f/2.8",
        aperture: "f/5.6",
        subject: "28mm wide street snapshot from a pocket camera, close quarters, deep zone focus, punchy high contrast, gritty texture, slightly spontaneous framing, shot on Ricoh GR IV",
        framing: "dynamic low-angle street snapshot",
        environment: "bustling metropolitan crosswalk with pedestrians caught mid-stride and bold architectural shadows",
        wardrobe: "dark trench coat and sneakers",
        mood: "decisive snap-focus documentary, high-contrast black-and-white street energy, pocket camera spontaneity",
        timeWeather: "noon_sun",
        lighting: "window_daylight",
        filmStock: "tri_x_400",
        aspectRatio: "3:2"
      },

      // 7. Aerial & Nadir Geometry
      cam_dji_mavic_4_pro_nadir: {
        profile: "dji_mavic_4_pro",
        lens: "Hasselblad 28mm-equivalent f/2.8 Aerial Optics",
        aperture: "f/4.0",
        subject: "straight-down nadir aerial photograph from a drone, flat graphic geometry of the ground, no horizon, crisp detail across the frame, clean natural color, shot on DJI Mavic 4 Pro",
        framing: "top-down 90-degree nadir aerial frame",
        environment: "coastal shoreline intersection where turquoise ocean waves break against geometric basalt sea cliffs and winding road",
        wardrobe: "none",
        mood: "pure graphic planar composition, zero perspective convergence, 100MP Hasselblad aerial color fidelity",
        timeWeather: "noon_sun",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "4:3"
      },

      // 8. Skin, Eyes & Hyperreal Portrait Masters
      cam_canon_eos_r5_ii_macro_iris: {
        profile: "canon_eos_r5_ii",
        lens: "Canon RF 100mm f/2.8L Macro IS USM",
        aperture: "f/11",
        subject: "extreme 1.4x macro photograph of a human eye, iris fibers and crypts in sharp detail, individual eyelashes and fine skin texture around the lid, focus-stacked so the whole iris is sharp, crisp catchlight on the cornea, shot on Canon R5 Mark II with RF 100mm macro",
        framing: "extreme macro iris and skin detail portrait",
        environment: "controlled studio macro bench with dedicated corneal catchlight",
        wardrobe: "none",
        mood: "1.4x optical magnification, focus-stacked iris crypts and ciliary zone, micro-capillary eyelid detail",
        timeWeather: "auto",
        lighting: "strobe_softbox",
        filmStock: "digital_raw",
        aspectRatio: "4:5"
      },
      cam_mamiya_rz67_kino_flo: {
        profile: "mamiya_rz67",
        lens: "Mamiya Sekor Z 140mm f/4.5 Macro",
        aperture: "f/5.6",
        subject: "tight medium format color film portrait, face filling the frame, twin vertical catchlights making the eyes shine, even frontal light revealing every pore and wrinkle, neutral expression, plain background, two soft fluorescent light banks on both sides of the face, shot on Mamiya RZ67 with Portra 800",
        framing: "tight character headshot",
        environment: "minimalist dark studio background with twin vertical Kino Flo fluorescent soft banks flanking the camera",
        wardrobe: "charcoal crewneck sweater",
        mood: "unsparing character portraiture, twin vertical fluorescent corneal catchlights, medium format 6x7 tonal gradation",
        timeWeather: "auto",
        lighting: "window_daylight",
        filmStock: "portra_400",
        aspectRatio: "4:5"
      },
      cam_polaroid_20x24_contact: {
        profile: "polaroid_20x24",
        lens: "Schneider 600mm f/11 for Polaroid 20x24",
        aperture: "f/11",
        subject: "giant 20x24 inch instant color photograph, life-size head portrait with no enlargement, extraordinary detail showing translucency of individual hairs and full skin topography, deeply saturated instant-film color, shot on a Polaroid 20x24 camera",
        framing: "life-size 20x24 inch contact portrait",
        environment: "mammoth studio camera room with neutral backdrop and high-output flash banks",
        wardrobe: "dark textured woolen jacket",
        mood: "monumental 1:1 contact optical scale, un-enlarged translucent hair strands, rich saturated Polacolor dye transfer",
        timeWeather: "auto",
        lighting: "strobe_para",
        filmStock: "provia_100f",
        aspectRatio: "4:5"
      },
      cam_canon_eos_r5_ii_vogue_soft: {
        profile: "canon_eos_r5_ii",
        lens: "Canon RF 85mm F1.2L USM (Reference Portrait Prime)",
        aperture: "f/1.4",
        subject: "Beauty editorial model with sculptural wet-look hair, radiant luminous skin, and piercing direct gaze",
        framing: "tight beauty headshot",
        environment: "warm sand-colored studio seamless backdrop with diffused beauty dish key light",
        wardrobe: "minimalist nude silk bandeau top",
        mood: "legendary Canon skin tone warmth, creamy background defocus, tack-sharp eyelashes, soft sculptural beauty",
        timeWeather: "auto",
        lighting: "beauty_dish",
        filmStock: "digital_raw",
        aspectRatio: "4:5"
      },
      cam_canon_eos_r5_ii_vogue_texture: {
        profile: "canon_eos_r5_ii",
        lens: "Canon RF 85mm F1.2L USM (Reference Portrait Prime)",
        aperture: "f/8.0",
        subject: "Beauty editorial model with sculptural hair, authentic human skin texture with resolved micro-pores and fine vellus hair, piercing direct gaze",
        framing: "tight beauty headshot",
        environment: "warm sand-colored studio seamless backdrop with crisp beauty dish key light and white bounce",
        wardrobe: "minimalist nude silk bandeau top",
        mood: "deep depth of field (~136mm DOF) resolving micro-pore architecture and unyielding dermal realism across entire facial plane",
        timeWeather: "auto",
        lighting: "beauty_dish",
        filmStock: "digital_raw",
        aspectRatio: "4:5"
      },
      cam_canon_eos_r5_ii_vogue: {
        profile: "canon_eos_r5_ii",
        lens: "Canon RF 85mm F1.2L USM (Reference Portrait Prime)",
        aperture: "f/1.4",
        subject: "Beauty editorial model with sculptural wet-look hair, radiant luminous skin, and piercing direct gaze",
        framing: "tight beauty headshot",
        environment: "warm sand-colored studio seamless backdrop with diffused beauty dish key light",
        wardrobe: "minimalist nude silk bandeau top",
        mood: "legendary Canon skin tone warmth, creamy background defocus, tack-sharp eyelashes",
        timeWeather: "auto",
        lighting: "beauty_dish",
        filmStock: "digital_raw",
        aspectRatio: "4:5"
      },

      // 9. Flagship Stacked & High-Resolution Systems
      cam_sony_a7r_vi_66mp_portrait: {
        profile: "sony_a7r_vi",
        lens: "Sony FE 85mm F1.4 GM II (SEL85F14GM2) [66.8MP Reference Portrait & Eye-AF Master]",
        aperture: "f/2.0",
        subject: "Editorial portrait of an artisan jeweler holding a raw emerald crystal up to studio light, microscopic iris crypts, fine vellus hair, resolved skin pores, and crystalline facets",
        framing: "tight head-and-shoulders editorial portrait",
        environment: "minimalist dark slate studio with precision Broncolor parabolic key strobe and subtle negative fill",
        wardrobe: "tailored charcoal merino turtleneck",
        mood: "Sony Alpha 7R VI 66.8MP (9984x6656) fully-stacked Exmor RS resolving authority, BIONZ XR2 Real-time Recognition AF+ near-eye lock, 16-stop dynamic range, and FE 85mm F1.4 GM II XA optical purity",
        timeWeather: "auto",
        lighting: "strobe_para",
        filmStock: "digital_raw",
        aspectRatio: "4:5"
      },
      cam_sony_a7r_vi_pixel_shift_arch: {
        profile: "sony_a7r_vi",
        lens: "Sony FE 28-70mm F2 GM (SEL2870GM) [Constant f/2.0 Prime-Killer Commercial Zoom]",
        aperture: "f/5.6",
        subject: "Haute horology master timepiece and architectural bronze astrolabe on a brushed basalt plinth, microscopic gear teeth, bevels, and 16-stop specular-to-shadow gradation",
        framing: "three-quarter commercial fine-art study",
        environment: "sunlit modernist concrete gallery with diffused clerestory skylight and zero vibration",
        wardrobe: "none",
        mood: "Sony Alpha 7R VI 66.8MP 16-shot Pixel Shift Multi Shooting composite acutance, 8.5-stop 5-axis IBIS stability, and 16-stop low-ISO dynamic latitude",
        timeWeather: "overcast",
        lighting: "architectural_skylight",
        filmStock: "digital_raw",
        aspectRatio: "4:5"
      },
      cam_sony_a1_ii_flash_freeze: {
        profile: "sony_a1_ii",
        lens: "Sony FE 85mm F1.4 GM II (SEL85F14GM2)",
        aperture: "f/2.8",
        subject: "Fencing athlete paused between lunges, perspiration glistening on brow, tack-sharp near-eye pupil focus",
        framing: "three-quarter athletic editorial portrait",
        environment: "minimalist dark gymnasium with high directional strobe freeze and black negative fill",
        wardrobe: "white textured fencing jacket with foil blade resting vertically",
        mood: "1/400s electronic stacked shutter freeze, brutal near-eye sharpness, zero motion blur",
        timeWeather: "auto",
        lighting: "strobe_para",
        filmStock: "digital_raw",
        aspectRatio: "9:11"
      },
      cam_sony_a7rv_macro_horology: {
        profile: "sony_a7rv",
        lens: "Sony FE 90mm f/2.8 Macro G OSS",
        aperture: "f/2.8",
        subject: "Senior watchmaker looking through brass loupe, placing tourbillon balance wheel with titanium tweezers",
        framing: "extreme macro iris and skin detail portrait",
        environment: "cluttered antique wooden workbench with miniature gear wheels and micro-screwdrivers",
        wardrobe: "dark wool vest and rolled-up striped cotton shirt",
        mood: "61MP microscopic precision, resolved epidermal pores, true 1:1 macro brass tooth reflections",
        timeWeather: "auto",
        lighting: "strobe_para",
        filmStock: "digital_raw",
        aspectRatio: "4:5"
      },
      cam_sony_a7rv_depixel_flat: {
        profile: "sony_a7rv",
        lens: "Sony FE 50mm f/1.2 GM (SEL50F12GM)",
        aperture: "f/5.6",
        subject: "High-resolution flat archival document reproduction and infographic restoration with crisp typography",
        framing: "perpendicular flat copy-stand reproduction",
        environment: "professional copy-stand studio with balanced 45-degree polarized illumination",
        wardrobe: "none",
        mood: "Universal De-Pixelate v2.0 protocol, zero geometric distortion, strict OCR typography preservation",
        timeWeather: "studio_soft",
        lighting: "strobe_softbox",
        filmStock: "digital_raw",
        aspectRatio: "4:5"
      },
      cam_canon_eos_r1_action: {
        profile: "canon_eos_r1",
        lens: "Canon RF 70-200mm F2.8L IS USM Z (Action & Sports Master)",
        aperture: "f/2.8",
        subject: "Prima ballerina caught at the floating zenith of a grand jeté leap across sunlit stage floor",
        framing: "dynamic full-body performance framing",
        environment: "historic opera house rehearsal hall with tall arched windows and dusty light shafts",
        wardrobe: "dusty rose rehearsal tulle skirt and fitted black leotard",
        mood: "stacked full-frame instantaneous motion freeze, decisive peak moment, athletic elegance",
        timeWeather: "window_daylight",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "16:9"
      },
      cam_panasonic_s1rii_micro: {
        profile: "panasonic_lumix_s1rii",
        lens: "Lumix S 100mm f/2.8 Macro (1:1 Micro-Detail Specialist)",
        aperture: "f/5.6",
        subject: "Botanical taxonomist dissecting rare cloud forest orchid petal with surgical micro-tweezers",
        framing: "1:1 macro scientific portrait",
        environment: "botany research laboratory bench with specimen glass jars and natural north daylight",
        wardrobe: "crisp white laboratory coat and dark slate glasses",
        mood: "micro-science optical purity, cellular petal vein relief, tactile pollen grains",
        timeWeather: "window_daylight",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "4:5"
      },
      cam_canon_eos_r6_iii_allrounder: {
        profile: "canon_eos_r6_iii",
        lens: "Canon RF 24-70mm F2.8L IS USM (Universal Fast Standard Zoom)",
        aperture: "f/2.8",
        subject: "Architect sketching schematic elevations at drafting table, sharp eye-tracking focus lock, rolled blueprints, precise graphite linework, and tactile paper texture",
        framing: "three-quarter editorial environmental portrait",
        environment: "modernist architectural studio with floor-to-ceiling glass, concrete surfaces, and subtle warm afternoon side-fill",
        wardrobe: "fitted charcoal merino knit sweater and matte titanium spectacles",
        mood: "Canon EOS R6 Mark III top-of-the-class all-rounder 32.5MP precision, next-gen autofocus eye lock, signature warm Canon skin tones, and rich highlight retention",
        timeWeather: "auto",
        lighting: "strobe_softbox",
        filmStock: "digital_raw",
        aspectRatio: "4:5"
      },
      cam_nikon_z5_ii_allrounder: {
        profile: "nikon_z5_ii",
        lens: "NIKKOR Z 24-70mm f/4 S (Versatile High-Resolution Standard)",
        aperture: "f/4.0",
        subject: "Ceramics artisan shaping a stoneware vase on spinning pottery wheel, clay slip textures, wet surface sheen, natural wrist tendons, and organic workshop light",
        framing: "medium documentary craft portrait",
        environment: "sunlit rustic pottery atelier with warm timber shelving, clay-dusted pottery tools, and soft northern window daylight",
        wardrobe: "dark indigo linen apron over rolled-up cream cotton shirt",
        mood: "Nikon Z 5 II versatile all-rounder full-frame 24MP fidelity, authentic skin pore micro-relief, unforced organic tonal transitions, and balanced dynamic latitude",
        timeWeather: "window_daylight",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "4:5"
      },
      cam_canon_g7x_iii_flash: {
        profile: "canon_powershot_g7x_iii",
        lens: "Integrated 8.8-36.8mm f/1.8-2.8 IS Lens @ 24mm f/1.8 equiv (Fast Wide Snapshot)",
        aperture: "f/4.0",
        subject: "Friends laughing over shared plates of yakitori, tactile steam rising, honest human micro-expressions, candid unposed joy",
        framing: "spontaneous intimate snapshot medium portrait",
        environment: "Bustling Tokyo Shinjuku Omoide Yokocho izakaya with red paper lanterns, smoky timber stalls, and dark night exterior",
        wardrobe: "casual oversized wool sweaters, vintage denim, and worn canvas tote",
        mood: "Direct on-camera xenon snapshot flash, warm Canon skin tones, rapid shadow falloff, deep 1-inch sensor environmental focus, authentic travel candid",
        timeWeather: "night",
        lighting: "hard_flash",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_fujifilm_xe5_reala_street: {
        profile: "fujifilm_x_e5",
        lens: "FUJINON XF 27mm f/2.8 R WR (41mm equivalent Pancake Street Prime)",
        aperture: "f/5.6",
        subject: "A kimono textile weaver walking past wooden machiya townhouses, holding a bamboo parasol, peaceful contemplative expression",
        framing: "eye-level rangefinder street documentary",
        environment: "Rain-washed cobblestone street in Kyoto Gion district with lattice wood facades, weeping willow branches, and soft ambient reflections",
        wardrobe: "hand-spun indigo cotton noragi jacket and linen hakama trousers",
        mood: "Fujifilm Reala Ace film simulation, 40.2MP X-Trans micro-acutance without anti-aliasing filter, organic silver halide grain, truthful shadow nuances",
        timeWeather: "afternoon",
        lighting: "window_daylight",
        filmStock: "classic_chrome",
        aspectRatio: "3:2"
      },
      cam_nikon_z50_ii_street: {
        profile: "nikon_z50_ii",
        lens: "NIKKOR Z DX 24mm f/1.7 (36mm equivalent Fast Prime)",
        aperture: "f/2.8",
        subject: "Young artisanal ceramicist inspecting a freshly thrown stoneware vase on a pottery wheel, fine clay speckles on fingertips and apron",
        framing: "three-quarter documentary artisan portrait",
        environment: "Sunlit loft pottery workshop with drying shelves of terra cotta and celadon pottery, dust motes in sunbeams",
        wardrobe: "heavy natural canvas work apron over a washed denim shirt",
        mood: "Nikon Picture Control documentary profile, EXPEED 7 razor edge acutance, honest neutral skin tones, agile APS-C depth of field",
        timeWeather: "afternoon",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_om_system_om5_ii_wild: {
        profile: "om_system_om5_ii",
        lens: "M.Zuiko Digital ED 12-40mm f/2.8 PRO II (24-80mm equivalent Weatherproof Standard)",
        aperture: "f/4.0",
        subject: "A wilderness ecologist in waterproof technical gear studying moisture-rich alpine moss and lichens beside a roaring glacial stream",
        framing: "environmental medium landscape portrait",
        environment: "Pacific Northwest temperate rainforest shrouded in swirling mountain mist, moss-draped ancient cedar trees, damp volcanic rock",
        wardrobe: "deep forest-green weatherproof Gore-Tex shell, technical trail trousers, waterproof hiking boots",
        mood: "OM System IP53 rugged weather-sealed capture, 7.5-stop Sync IS handheld sharpness, deep Micro Four Thirds depth of field, vibrant natural greens",
        timeWeather: "overcast",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "4:3"
      },
      cam_lumix_g97_hybrid_doc: {
        profile: "panasonic_lumix_g97",
        lens: "Leica DG Vario-Elmarit 12-60mm f/2.8-4.0 ASPH POWER O.I.S. (24-120mm equivalent Travel Standard)",
        aperture: "f/4.0",
        subject: "Master leather craftsman beveling the edge of a bespoke bridle leather saddle, tactile grain, brass rivets, focused artisan dedication",
        framing: "three-quarter craft documentary portrait",
        environment: "Historic Florentine leather workshop with aged wooden workbenches, rows of specialized cutting awls, and warm tungsten worklamps",
        wardrobe: "worn oiled leather apron over rolled-up chambray work shirt",
        mood: "Panasonic Lumix G97 V-Log L wide tonal latitude, Leica DG optical acutance, Dual I.S. 2 stability, cinematic shadow roll-off and rich tactile leather grain",
        timeWeather: "afternoon",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_sony_a7c_ii_cinetone: {
        profile: "sony_a7c_ii",
        lens: "Sony FE 40mm F2.5 G (SEL40F25G Compact Street Prime)",
        aperture: "f/2.8",
        subject: "Contemporary fashion stylist with sleek tailored blazer crossing an avenue, confident stride, dynamic eye contact",
        framing: "three-quarter street editorial portrait",
        environment: "Milan Via Montenapoleone fashion district with neoclassical stone colonnades, luxury storefront reflections, and clean golden-hour backlight",
        wardrobe: "charcoal tailored double-breasted wool blazer, silk scarf, minimalist silver jewelry",
        mood: "Sony A7C II 33MP full-frame planar isolation, S-Cinetone cinematic skin modeling, BIONZ XR AI eye-tracking acutance, compact rangefinder street elegance",
        timeWeather: "golden_hour",
        lighting: "golden_hour",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_nikon_d850_portrait_master: {
        profile: "nikon_d850",
        lens: "AF-S NIKKOR 105mm f/1.4E ED (Reference 3D Hi-Fi Portrait & Editorial Prime)",
        aperture: "f/2.0",
        subject: "Editorial portrait subject with natural skin pores, fine vellus hair, expressive gaze, and three-dimensional subject separation",
        framing: "three-quarter editorial portrait",
        environment: "sunlit architectural garden courtyard with warm limestone arches and dappled foliage backlight",
        wardrobe: "tailored linen jacket over fine cotton shirt",
        mood: "Best DSLR Overall: Nikon D850 45.7MP OLPF-less FX BSI CMOS at Base ISO 64 (14.8 EV dynamic range), 153-point Multi-CAM 20K eye lock, and 105mm f/1.4E 3D Hi-Fi bokeh",
        timeWeather: "golden_hour",
        lighting: "golden_hour",
        filmStock: "digital_raw",
        aspectRatio: "4:5"
      },
      cam_nikon_d850_landscape_iso64: {
        profile: "nikon_d850",
        lens: "AF-S NIKKOR 14-24mm f/2.8G ED (Legendary Ultra-Wide Landscape & Architecture Zoom)",
        aperture: "f/8.0",
        subject: "Rugged alpine mountain tarn reflecting jagged granite peaks at dawn, crystalline foreground rocks and wet alpine moss",
        framing: "wide environmental landscape vista",
        environment: "high-altitude Dolomites mountain pass at first light with glowing golden peaks and deep cobalt valley shadows",
        wardrobe: "none",
        mood: "Nikon D850 Base ISO 64 (expandable to ISO 32 Lo-1) 14.8-stop dynamic range authority, OLPF-less 45.7MP corner-to-corner micro-acutance",
        timeWeather: "golden_hour",
        lighting: "golden_hour",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_nikon_d500_action_wildlife: {
        profile: "nikon_d500",
        lens: "AF-S NIKKOR 500mm f/5.6E PF ED VR (750mm equivalent Phase Fresnel Action & Wildlife Prime)",
        aperture: "f/5.6",
        subject: "Peregrine falcon banking sharply in mid-air flight, every feather barbule and golden talon frozen at 1/4000s",
        framing: "tight super-telephoto wildlife action frame",
        environment: "windswept coastal cliffside with muted ocean spray and soft overcast daylight",
        wardrobe: "none",
        mood: "Best DSLR for Sports & Action: Nikon D500 20.9MP OLPF-less DX sensor, edge-to-edge 153-point Multi-CAM 20K AF lock, 10 fps burst authority",
        timeWeather: "overcast",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_pentax_k1_ii_pixel_shift: {
        profile: "pentax_k1_ii",
        lens: "HD PENTAX-D FA* 50mm F1.4 SDM AW (Star-Series Weather-Sealed Reference Prime)",
        aperture: "f/5.6",
        subject: "Highland geologist examining ancient basalt columns beside a misty waterfall, tactile wet stone and wool tweed weave",
        framing: "three-quarter environmental portrait",
        environment: "storm-swept Scottish Isle of Skye basalt cliffside with cascading waterfall and dramatic cloud breaks",
        wardrobe: "weatherproof waxed oilskin coat and heritage wool sweater",
        mood: "Best Value Full-Frame DSLR: Pentax K-1 Mark II 36.4MP AA-filter-free sensor, Pixel Shift Resolution II per-pixel RGB fidelity, 5-axis SR II stabilization",
        timeWeather: "overcast",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_nikon_d780_enthusiast: {
        profile: "nikon_d780",
        lens: "AF-S NIKKOR 24-120mm f/4G ED VR (Versatile FX All-Rounder Constant-Aperture Zoom)",
        aperture: "f/4.0",
        subject: "Luthier hand-varnishing a spruce violin top under warm workshop window light, fine wood curls and amber resin sheen",
        framing: "medium environmental craft portrait",
        environment: "historic Cremona violin-making atelier with hanging maple backs, gouges, and late-afternoon golden light",
        wardrobe: "linen craftsman shirt with rolled sleeves and leather apron",
        mood: "Best Full-Frame DSLR for Enthusiasts: Nikon D780 24.5MP FX BSI CMOS low-light purity, EXPEED 6 color science, hybrid 273-point eye-AF",
        timeWeather: "golden_hour",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_canon_eos_5d_iv_pro: {
        profile: "canon_eos_5d_iv",
        lens: "Canon EF 85mm f/1.4L IS USM (Reference Professional Portrait & Editorial Prime)",
        aperture: "f/2.0",
        subject: "Bride and groom sharing a quiet candid laugh under stone colonnade, luminous skin tones and intricate lace embroidery",
        framing: "three-quarter editorial wedding portrait",
        environment: "sunlit Italian villa courtyard with travertine columns, olive trees, and warm golden-hour rim light",
        wardrobe: "bespoke ivory silk-lace gown and tailored black tuxedo",
        mood: "Best Professional DSLR: Canon EOS 5D Mark IV 30.4MP Dual Pixel RAW acuity, 61-point Reticular AF II, signature warm Canon L-series skin tones",
        timeWeather: "golden_hour",
        lighting: "golden_hour",
        filmStock: "digital_raw",
        aspectRatio: "4:5"
      },
      cam_canon_eos_5d_iii_classic: {
        profile: "canon_eos_5d_iii",
        lens: "Canon EF 50mm f/1.2L USM (Classic Editorial & Wedding Character Prime)",
        aperture: "f/1.8",
        subject: "Musician tuning an acoustic guitar on a sunlit brownstone stoop, warm golden skin tones and soulful direct gaze",
        framing: "medium environmental portrait",
        environment: "tree-lined Brooklyn brownstone street in late afternoon sun with warm brick shadows",
        wardrobe: "vintage faded denim jacket over cotton henley",
        mood: "Best Value Classic Full-Frame DSLR: Canon EOS 5D Mark III 22.3MP large-pixel organic highlight roll-off and EF 50mm f/1.2L painterly bokeh",
        timeWeather: "golden_hour",
        lighting: "golden_hour",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_canon_eos_90d_enthusiast: {
        profile: "canon_eos_90d",
        lens: "Canon EF-S 17-55mm f/2.8 IS USM (27-88mm equivalent Constant-Aperture Enthusiast Zoom)",
        aperture: "f/4.0",
        subject: "Vintage motorsport mechanic adjusting dual carburetors on a classic silver roadster in paddock daylight",
        framing: "three-quarter documentary action portrait",
        environment: "classic racing circuit paddock with polished aluminum bodywork, leather straps, and crisp morning sun",
        wardrobe: "oil-smudged racing coveralls and driving gloves",
        mood: "Best DSLR for Enthusiasts: Canon EOS 90D 32.5MP high-density APS-C detail, 45-point cross-type AF, 10 fps speed",
        timeWeather: "noon_sun",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_canon_eos_850d_travel: {
        profile: "canon_eos_850d",
        lens: "Canon EF-S 18-135mm f/3.5-5.6 IS USM (29-216mm equivalent Nano USM All-in-One Travel Zoom)",
        aperture: "f/5.6",
        subject: "Traveler browsing hand-painted ceramics at an open-air Mediterranean market stall, vibrant glazes and warm sunlight",
        framing: "three-quarter travel documentary portrait",
        environment: "sun-drenched Lisbon tiled alleyway with yellow tram in distance and terracotta rooftops",
        wardrobe: "breathable olive linen shirt and woven leather crossbody bag",
        mood: "Best DSLR for Travel: Canon EOS 850D (Rebel T8i) 24.1MP APS-C clarity, 45-point cross-type AF, vibrant DIGIC 8 travel color",
        timeWeather: "golden_hour",
        lighting: "golden_hour",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_canon_eos_250d_lightweight: {
        profile: "canon_eos_250d",
        lens: "Canon EF 50mm f/1.8 STM (80mm equivalent Fast Portrait & Everyday Prime)",
        aperture: "f/2.2",
        subject: "Young florist arranging fresh peonies and eucalyptus at a sunlit sidewalk flower stand, natural warm smile",
        framing: "tight head-and-shoulders everyday portrait",
        environment: "charming neighborhood flower shop storefront with wooden crates, kraft paper wraps, and soft morning shade",
        wardrobe: "soft cream knit cardigan and canvas florist apron",
        mood: "Best Lightweight DSLR: Canon EOS 250D (Rebel SL3) 24.1MP sensor with EF 50mm f/1.8 STM 80mm-equivalent creamy bokeh and warm skin tones",
        timeWeather: "overcast",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "4:5"
      },
      cam_nikon_d3500_beginner: {
        profile: "nikon_d3500",
        lens: "AF-S DX NIKKOR 35mm f/1.8G (52.5mm equivalent Fast Normal Everyday Prime)",
        aperture: "f/2.8",
        subject: "Weekend gardener tending heirloom tomatoes and wooden raised beds in a sunny backyard garden, relaxed authentic smile",
        framing: "three-quarter everyday outdoor portrait",
        environment: "sunlit residential backyard garden with green foliage, terracotta pots, and natural afternoon daylight",
        wardrobe: "casual cotton t-shirt and worn blue jeans",
        mood: "Best Beginner DSLR: Nikon D3500 24.2MP OLPF-less DX CMOS crispness, 35mm f/1.8G natural normal perspective, honest Nikon color",
        timeWeather: "golden_hour",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_sony_a6700_sigma1850: {
        profile: "sony_a6700",
        lens: "Sigma 18-50mm f/2.8 DC DN | C (E-mount, 27-75mm equivalent — #1 Bestseller in Japan)",
        aperture: "f/4.0",
        subject: "Street fashion photographer pausing under cedar eaves during brisk morning commute, crisp natural skin detail and spontaneous glance",
        framing: "three-quarter street documentary portrait",
        environment: "Shibuya side-street with clean stone paving, brushed steel café storefront, and soft reflected morning daylight",
        wardrobe: "tailored olive field jacket over fine charcoal knit",
        mood: "Sony Alpha 6700 26.0MP APS-C BSI AI Eye AF precision, Sigma 18-50mm f/2.8 DC DN | C snappy micro-contrast",
        timeWeather: "morning_fog",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_sony_fx30_s35_cinema: {
        profile: "sony_fx30",
        lens: "Sigma 18-50mm f/2.8 DC DN | C (E-mount, 27-75mm equiv. Compact Super 35 Cinema Zoom)",
        aperture: "f/2.8",
        subject: "Indie musician tuning a weathered acoustic guitar backstage beside warm dressing-room vanity bulbs",
        framing: "cinematic Super 35 medium portrait",
        environment: "Intimate timber backstage greenroom with coiled instrument cables and warm practical tungsten glow",
        wardrobe: "vintage washed denim jacket over black cotton tee",
        mood: "Sony FX30 Super 35 6K-oversampled cinema frame, Dual Base ISO 800/2500 shadow purity, S-Cinetone skin tones",
        timeWeather: "night",
        lighting: "tungsten_candle",
        filmStock: "arri_logc4",
        aspectRatio: "16:9"
      },
      cam_sony_a9_iii_global: {
        profile: "sony_a9_iii",
        lens: "Sony FE 50mm F1.2 GM (SEL50F12GM Reference High-Speed Prime)",
        aperture: "f/2.8",
        subject: "Track sprinter exploding from starting blocks through fine misted water spray frozen razor-sharp at 1/80,000s",
        framing: "decisive high-speed full-body action frame",
        environment: "Sun-drenched Olympic stadium track lane with crisp chalk lines and suspended airborne water droplets",
        wardrobe: "technical compression racing singlet and track spikes",
        mood: "Sony Alpha 9 III Global Shutter zero rolling distortion, 1/80,000s flash sync overpowering midday sun",
        timeWeather: "noon_sun",
        lighting: "strobe_para",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_sony_a7_v_hybrid: {
        profile: "sony_a7_v",
        lens: "Sigma 28-70mm f/2.8 DG DN | C (470g Compact Constant-f/2.8 Standard Zoom)",
        aperture: "f/4.0",
        subject: "Industrial furniture designer inspecting walnut joinery inside a sunlit timber studio, relaxed authentic presence",
        framing: "three-quarter editorial portrait",
        environment: "Nordic woodworking loft with tall factory windows and sawdust suspended in warm afternoon daylight",
        wardrobe: "heavy indigo work shirt and raw selvedge apron",
        mood: "Sony Alpha 7 V 33MP partially-stacked OLPF-less sharpness with BIONZ XR2 truthful skin warmth",
        timeWeather: "afternoon",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_sony_a7cr_travel61mp: {
        profile: "sony_a7cr",
        lens: "Sigma 85mm f/1.4 DG DN Art (Compact High-Res Portrait Prime)",
        aperture: "f/2.8",
        subject: "Violin restorer holding an amber varnished scroll near a stone courtyard window, extraordinary 61MP micro-texture",
        framing: "three-quarter compact full-frame portrait",
        environment: "Historic Cremona stone luthier workshop bathed in soft directional Italian afternoon sun",
        wardrobe: "fine beige linen shirt with rolled sleeves",
        mood: "Sony Alpha 7CR 61.0MP OLPF-less pocketable medium-format acuity, Sigma 85mm f/1.4 DG DN Art creaminess",
        timeWeather: "afternoon",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_canon_r7_apsc: {
        profile: "canon_eos_r7",
        lens: "Sigma 18-50mm f/2.8 DC DN | C (RF mount, 29-80mm equivalent APS-C Standard Zoom)",
        aperture: "f/4.0",
        subject: "Wildlife conservationist tracking coastal seabirds from windswept basalt cliffs, crisp 32.5MP feather and windbreaker detail",
        framing: "three-quarter outdoor expedition portrait",
        environment: "Rugged North Atlantic sea cliffs with rolling coastal mist and muted sea-spray daylight",
        wardrobe: "weatherproof slate-navy shell jacket and binoculars strap",
        mood: "Canon EOS R7 32.5MP APS-C reach with Sigma 18-50mm f/2.8 DC DN RF clarity and 8-stop IBIS stability",
        timeWeather: "overcast",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_canon_r3_flagship: {
        profile: "canon_eos_r3",
        lens: "Canon RF 85mm F1.2L USM (Reference Professional Portrait Prime)",
        aperture: "f/2.0",
        subject: "Prima ballerina standing poised backstage beside velvet curtains illuminated by warm golden stage spill",
        framing: "integrated-grip flagship three-quarter portrait",
        environment: "Grand opera house wings with warm tungsten practicals and soft rim haze",
        wardrobe: "classic ivory satin rehearsal wrap",
        mood: "Canon EOS R3 24.1MP stacked BSI Eye Control AF precision, luminous RF 85mm f/1.2L shallow depth",
        timeWeather: "golden_hour",
        lighting: "golden_hour",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_canon_r5c_8k_hybrid: {
        profile: "canon_eos_r5_c",
        lens: "Canon RF 28-70mm f/2.8 IS STM (Compact Constant-f/2.8 Gimbal & Hybrid Zoom)",
        aperture: "f/4.0",
        subject: "Architectural lighting director adjusting a brass gallery fixture in soft afternoon skylight",
        framing: "hybrid 8K cinema and 45MP stills medium portrait",
        environment: "Contemporary concrete museum gallery with warm timber benches and diffused clerestory light",
        wardrobe: "minimalist tailored slate overshirt",
        mood: "Canon EOS R5 C 45MP stills sharpness merged with active-cooled 8K Cinema EOS dynamic roll-off",
        timeWeather: "afternoon",
        lighting: "window_daylight",
        filmStock: "arri_logc4",
        aspectRatio: "16:9"
      },
      cam_canon_c80_cinema: {
        profile: "canon_eos_c80",
        lens: "Canon RF 24-70mm F2.8L IS USM (Cinema Production Workhorse Zoom)",
        aperture: "f/2.8",
        subject: "Jazz trumpeter seated inside a dimly lit basement club illuminated by warm single-source tungsten practicals",
        framing: "cinematic 17:9 DCI medium frame",
        environment: "Brick jazz cellar with gleaming brass horn reflections and soft atmospheric haze",
        wardrobe: "classic charcoal tailored blazer over unbuttoned collar",
        mood: "Canon EOS C80 BSI Stacked Triple Base ISO 3200/12800 cleanliness with 16-stop Canon Log 2 highlight roll-off",
        timeWeather: "night",
        lighting: "tungsten_candle",
        filmStock: "arri_logc4",
        aspectRatio: "16:9"
      },
      cam_nikon_z8_flagship: {
        profile: "nikon_z8",
        lens: "NIKKOR Z 24-70mm f/2.8 S II (Mark II Flagship Constant-f/2.8 S-Line Zoom)",
        aperture: "f/4.0",
        subject: "Orchestral conductor reviewing sheet music beside tall arched conservatory windows in pure ISO 64 daylight",
        framing: "three-quarter flagship hybrid portrait",
        environment: "Historic limestone conservatory hall bathed in crisp afternoon north light",
        wardrobe: "tailored black wool frock coat and crisp cotton cuffs",
        mood: "Nikon Z 8 45.7MP stacked EXPEED 7 precision at ISO 64 base sensitivity with NIKKOR Z 24-70mm f/2.8 S II clarity",
        timeWeather: "afternoon",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_nikon_z6iii_hybrid: {
        profile: "nikon_z6_iii",
        lens: "NIKKOR Z 24-120mm f/4 S (All-Rounder Travel & Documentary S-Line Zoom)",
        aperture: "f/4.0",
        subject: "Coastal lighthouse keeper standing on a wet stone jetty at blue hour beneath glowing twilight clouds",
        framing: "three-quarter twilight documentary portrait",
        environment: "North Sea granite harbor pier with damp reflections and distant amber beacon light",
        wardrobe: "heavy waxed fisherman's jacket and wool knit beanie",
        mood: "Nikon Z 6 III partially-stacked -10 EV autofocus and 8-stop Focus-Point VR twilight sharpness",
        timeWeather: "blue_hour",
        lighting: "window_daylight",
        filmStock: "digital_raw",
        aspectRatio: "3:2"
      },
      cam_nikon_zf_heritage: {
        profile: "nikon_zf",
        lens: "NIKKOR Z 40mm f/2 SE (Special Edition Classic Heritage Street Prime)",
        aperture: "f/2.8",
        subject: "Independent bookshop owner stacking vintage first editions inside a rain-streaked storefront window",
        framing: "classic 40mm heritage street portrait",
        environment: "Edinburgh old-town stone bookshop with warm interior reading lamps against cool overcast rain",
        wardrobe: "herringbone tweed vest and tortoise-shell glasses",
        mood: "Nikon Z f 24.5MP BSI heritage tactile aesthetic paired with NIKKOR Z 40mm f/2 SE micro-contrast",
        timeWeather: "overcast",
        lighting: "window_daylight",
        filmStock: "classic_chrome",
        aspectRatio: "3:2"
      },
      cam_om_system_om3_fomapan400: {
        profile: "om_system_om3",
        lens: "M.Zuiko Digital ED 17mm f/1.8 II (34mm equivalent Compact Weather-Sealed Street Prime)",
        aperture: "f/2.8",
        subject: "Everyday street and documentary black-and-white photograph capturing weathered cobblestones, café awning shadows, and an unposed pedestrian walking past stone archways, traditional Fomapan 400 negative rendering and tactile monochrome grain",
        framing: "34mm-equivalent heritage street documentary",
        environment: "Central European historic cobblestone street with dramatic overcast shadows and textured plastered walls",
        wardrobe: "classic wool overcoat and worn leather satchel",
        mood: "OM System OM-3 Creative Dial Monochrome Profile Control emulating Fomapan 400 film grain, deep blacks, and rich analog midtones",
        timeWeather: "overcast",
        lighting: "window_daylight",
        filmStock: "tri_x_400",
        aspectRatio: "4:3"
      }
    };

    // =========================================================================
    // CALIBRATED AMBIENT & LIGHTING PRESETS (Organized by Environmental Style)
    // =========================================================================
    const AMBIENT_PRESETS = {
      // 1. Cities & Urban Streetscapes
      amb_paris_haussmann: {
        environment: "wet cobblestone Paris street in Saint-Germain, limestone Haussmann facade in background with zinc rooftops",
        timeWeather: "overcast",
        cityVibe: "paris",
        lighting: "window_daylight",
        mood: "effortless European sophistication, contemplative, authentic Parisian elegance",
        wardrobe: "tailored navy wool trench coat and gray cashmere scarf",
        filmStock: "digital_raw"
      },
      amb_tokyo_shinjuku: {
        environment: "narrow rain-soaked alleyway in Shinjuku with glowing neon signs and reflective puddles",
        timeWeather: "rainy_wet",
        cityVibe: "tokyo",
        lighting: "tungsten_candle",
        mood: "melancholic, cinematic, vivid night atmosphere with saturated reflections",
        wardrobe: "dark oversized coat with glistening raindrops on shoulders",
        filmStock: "cinestill_800t"
      },
      amb_nyc_soho_loft: {
        environment: "sunlit SoHo loft exterior with historic cast-iron columns, fire escapes, and Belgian block cobblestones",
        timeWeather: "golden_hour",
        cityVibe: "nyc",
        lighting: "golden_hour",
        mood: "sharp, modern, vibrant creative energy with raking morning sunlight",
        wardrobe: "minimalist black blazer, crisp white t-shirt, tailored trousers",
        filmStock: "digital_raw"
      },
      amb_london_mayfair: {
        environment: "Mayfair street with weathered Portland stone, black wrought-iron railings, and gentle misty drizzle",
        timeWeather: "overcast",
        cityVibe: "london",
        lighting: "window_daylight",
        mood: "understated British refinement, calm overcast atmosphere",
        wardrobe: "charcoal tweed overcoat and leather Chelsea boots",
        filmStock: "portra_400"
      },
      amb_milan_portico: {
        environment: "lofty marble portico in Brera design district with geometric sunbeam shadows and sunlit courtyard",
        timeWeather: "noon_sun",
        cityVibe: "milan",
        lighting: "strobe_para",
        mood: "commanding, sophisticated Italian fashion with high-contrast shadow carving",
        wardrobe: "sharp structured camel wool coat and dark sunglasses",
        filmStock: "portra_160"
      },
      amb_kyoto_gion: {
        environment: "historic Gion preservation lane with dark aged cedar lattice timber, glowing amber paper lanterns, and wet flagstones",
        timeWeather: "rainy_wet",
        cityVibe: "tokyo",
        lighting: "tungsten_candle",
        mood: "serene, contemplative, ancient Japanese atmospheric evening",
        wardrobe: "indigo-dyed heavy linen smock and wooden geta footwear",
        filmStock: "portra_400"
      },
      amb_berlin_concrete: {
        environment: "raw board-formed concrete industrial courtyard in Berlin Mitte with exposed steel beams and gravel",
        timeWeather: "overcast",
        cityVibe: "none",
        lighting: "window_daylight",
        mood: "stark brutalist minimalism, cold industrial aesthetic",
        wardrobe: "monochromatic black technical parka and heavyweight trousers",
        filmStock: "digital_raw"
      },

      // 2. Luxury Hospitality & Architectural Sanctuaries
      amb_amalfi_terrace: {
        environment: "private terracotta terrace of a cliffside boutique hotel overlooking the deep azure Mediterranean sea",
        timeWeather: "golden_hour",
        cityVibe: "mediterranean",
        lighting: "golden_hour",
        mood: "peaceful luxury, serene warmth, slow coastal living",
        wardrobe: "unbleached relaxed white linen shirt and light linen trousers",
        filmStock: "portra_160"
      },
      amb_manhattan_penthouse: {
        environment: "modernist luxury penthouse living room with smoked oak flooring, marble accents, and floor-to-ceiling skyline views",
        timeWeather: "morning_fog",
        cityVibe: "nyc",
        lighting: "architectural_skylight",
        mood: "quiet contemplation, refined architectural luxury",
        wardrobe: "fine ribbed dark knit sweater and tailored wool trousers",
        filmStock: "digital_raw"
      },
      amb_paris_palace_lobby: {
        environment: "historic Grand Hotel lobby with fluted plaster columns, warm crystal chandeliers, gilded mirrors, and marble hearth",
        timeWeather: "night_city",
        cityVibe: "paris",
        lighting: "tungsten_candle",
        mood: "opulent, cinematic, dignified European grandeur",
        wardrobe: "tailored midnight blue double-breasted suit",
        filmStock: "classic_chrome"
      },
      amb_kyoto_ryokan: {
        environment: "traditional luxury ryokan interior with natural tatami mats, sliding shoji screens, and morning light on moss garden",
        timeWeather: "window_daylight",
        cityVibe: "none",
        lighting: "window_daylight",
        mood: "zen tranquility, meditative quiet, organic natural textures",
        wardrobe: "natural raw silk yukata robe with dark sash",
        filmStock: "provia_100f"
      },
      amb_alpine_chalet: {
        environment: "Swiss luxury alpine chalet salon with roaring raw granite hearth, floor-to-ceiling snow views, and timber beams",
        timeWeather: "overcast",
        cityVibe: "none",
        lighting: "tungsten_candle",
        mood: "hygge warmth, tactile comfort against alpine winter chill",
        wardrobe: "chunky ivory ribbed cashmere turtleneck and flannel trousers",
        filmStock: "portra_400"
      },
      amb_speakeasy_lounge: {
        environment: "speakeasy cocktail lounge with curved mahogany bar, dim amber filament bulbs, and midnight velvet drapery",
        timeWeather: "night_city",
        cityVibe: "none",
        lighting: "rembrandt_key",
        mood: "intimate, moody, cinematic storytelling",
        wardrobe: "crisp unbuttoned collar shirt and vintage leather jacket",
        filmStock: "arri_logc4"
      },

      // 3. Coastal, Maritime & Island Escapes
      amb_mediterranean_cliff: {
        environment: "whitewashed Mediterranean cliffside village with vibrant bougainvillea, sun-bleached stone, and deep blue ocean",
        timeWeather: "noon_sun",
        cityVibe: "mediterranean",
        lighting: "golden_hour",
        mood: "sun-drenched, radiant, timeless summer warmth",
        wardrobe: "flowing sky-blue cotton sundress with delicate embroidery",
        filmStock: "portra_160"
      },
      amb_atlantic_dunes: {
        environment: "coastal sand dunes leading to an open ocean beach at low tide with windswept sea oats",
        timeWeather: "golden_hour",
        cityVibe: "none",
        lighting: "golden_hour",
        mood: "raw coastal beauty, free, natural salt air",
        wardrobe: "chunky cream cable-knit wool sweater and weathered denim",
        filmStock: "portra_400"
      },
      amb_nordic_fjord: {
        environment: "Norwegian coastal fjord with dark mist-shrouded peaks, dark wet granite rocks, and pine fringe",
        timeWeather: "morning_fog",
        cityVibe: "scandinavia",
        lighting: "window_daylight",
        mood: "epic nature, vast monumental scale, crisp northern air",
        wardrobe: "mustard yellow technical rain parka and waterproof hiking boots",
        filmStock: "classic_chrome"
      },
      amb_tropical_shore: {
        environment: "secluded tropical beach with gentle surf, wet sand, and coconut palm silhouettes against orange twilight",
        timeWeather: "golden_hour",
        cityVibe: "none",
        lighting: "golden_hour",
        mood: "peaceful daily life, grounded, sun-baked serenity",
        wardrobe: "faded linen shirt and roll-up cotton trousers",
        filmStock: "portra_400"
      },
      amb_big_sur_bluffs: {
        environment: "high dramatic coastal cliffs over crashing Pacific surf with dense marine layer fog breaking into warm golden sun",
        timeWeather: "morning_fog",
        cityVibe: "none",
        lighting: "golden_hour",
        mood: "untamed wilderness, awe-inspiring maritime atmosphere",
        wardrobe: "waxed canvas field coat and heavy wool beanie",
        filmStock: "portra_400"
      },

      // 4. Terroir, Rural Landscapes & Wild Nature
      amb_tuscan_vineyard: {
        environment: "sun-drenched Tuscan vineyard on rolling hills with cypress trees and warm late afternoon golden dust",
        timeWeather: "golden_hour",
        cityVibe: "mediterranean",
        lighting: "golden_hour",
        mood: "earthy, authentic, slow agrarian rhythm",
        wardrobe: "rustic chambray shirt and dirt-stained leather work gloves",
        filmStock: "portra_400"
      },
      amb_pnw_pine_forest: {
        environment: "dense Pacific Northwest pine forest mountain trail, mossy Douglas fir canopy, and damp cedar earth",
        timeWeather: "morning_fog",
        cityVibe: "none",
        lighting: "window_daylight",
        mood: "quiet solitary wilderness, cool damp mountain air",
        wardrobe: "heavy red-and-black wool flannel overshirt and leather boots",
        filmStock: "portra_400"
      },
      amb_cotswolds_garden: {
        environment: "English country stone cottage garden overflowing with climbing roses, delphiniums, and dry-stone walls",
        timeWeather: "overcast",
        cityVibe: "london",
        lighting: "window_daylight",
        mood: "pastoral, romantic, gentle morning English daylight",
        wardrobe: "waxed cotton jacket and sage linen dress",
        filmStock: "portra_160"
      },
      amb_mojave_desert: {
        environment: "red sandstone canyon rim with deep geological strata, raking dune shadows, and distant desert haze",
        timeWeather: "noon_sun",
        cityVibe: "none",
        lighting: "golden_hour",
        mood: "monumental scale, ancient earth, adventurous stillness",
        wardrobe: "khaki canvas safari jacket and wide-brim felt hat",
        filmStock: "provia_100f"
      },
      amb_highland_moor: {
        environment: "Scottish Highlands peat moorland covered in blooming purple heather under low dramatic storm clouds",
        timeWeather: "overcast",
        cityVibe: "none",
        lighting: "window_daylight",
        mood: "brooding, wild, romantic solitude",
        wardrobe: "heavy Harris Tweed jacket and waterproof leather field boots",
        filmStock: "portra_160"
      },

      // 5. High-End Commercial Studio & Exhibition
      amb_cosmetic_packshot: {
        environment: "high-end commercial studio cyclorama with dual diffused strip softboxes and black flag negative fill",
        timeWeather: "studio_soft",
        cityVibe: "none",
        lighting: "strobe_softbox",
        mood: "pristine, tactile, ultra-premium commercial quality",
        wardrobe: "none",
        filmStock: "digital_raw"
      },
      amb_haute_couture_studio: {
        environment: "pure white infinity cove photo studio with subtle floor reflections and giant Broncolor Para 220 strobe",
        timeWeather: "auto",
        cityVibe: "none",
        lighting: "strobe_para",
        mood: "sculptural high-fashion elegance, pristine micro-contrast",
        wardrobe: "unbleached raw ivory silk draped architectural dress",
        filmStock: "portra_160"
      },
      amb_sculptor_atelier: {
        environment: "historic Carrara limestone atelier with half-carved statues and raking morning sunlight beams",
        timeWeather: "morning_fog",
        cityVibe: "none",
        lighting: "window_daylight",
        mood: "intense concentration, raw craftsmanship, suspended marble dust",
        wardrobe: "heavy indigo canvas workshirt and stained leather apron",
        filmStock: "classic_chrome"
      },
      amb_horologist_bench: {
        environment: "cluttered antique wooden workbench with miniature gear wheels, watchmaker loupes, and brass shavings",
        timeWeather: "auto",
        cityVibe: "none",
        lighting: "strobe_para",
        mood: "microscopic precision, quiet mastery",
        wardrobe: "dark wool vest and rolled-up striped cotton shirt",
        filmStock: "digital_raw"
      },
      amb_museum_rotunda: {
        environment: "soaring neoclassical museum rotunda with polished marble floor, fluted columns, and glass skylight",
        timeWeather: "overcast",
        cityVibe: "none",
        lighting: "architectural_skylight",
        mood: "scholarly majesty, timeless architectural symmetry",
        wardrobe: "bespoke charcoal three-piece suit with silk tie",
        filmStock: "portra_160"
      },
      amb_commercial_gobo_copy: {
        environment: "architectural limestone studio plinth with sharp raking Venetian blind shadow patterns and negative copy-space",
        timeWeather: "auto",
        cityVibe: "none",
        lighting: "strobe_para",
        mood: "prestigious commercial luxury, pristine high-acutance minimalism",
        wardrobe: "none",
        filmStock: "digital_raw"
      },

      // 6. Mastery Protocols & Technical Directives
      amb_4d_liquid_glass: {
        environment: "deep opaque black softly blurred studio void with controlled contour rim glow",
        timeWeather: "auto",
        cityVibe: "none",
        lighting: "strobe_para",
        mood: "hypnotic avant-garde editorial, pristine optical precision",
        wardrobe: "bespoke black liquid-glass and latex bodysuit with contoured structural paneling",
        filmStock: "digital_raw"
      },
      amb_heavyweight_morphology: {
        environment: "minimalist concrete locker pavilion, raking directional skylight",
        timeWeather: "auto",
        cityVibe: "none",
        lighting: "window_rake",
        mood: "dignified power, quiet rebellion, calm intensity",
        wardrobe: "ribbed athletic compression tank conforming naturally to enlarged torso",
        filmStock: "digital_raw"
      },
      amb_baryta_print_prepress: {
        environment: "Kyoto pottery atelier, clay dust suspended in directional sunlight",
        timeWeather: "auto",
        cityVibe: "none",
        lighting: "daylight_diffuse",
        mood: "timeless artisanal presence, exhibition fine art acutance",
        wardrobe: "indigo dyed heavy linen smock",
        filmStock: "digital_raw"
      },
      amb_depixel_v2_restoration: {
        environment: "professional document copystand with 45-degree balanced polarization and zero reflections",
        timeWeather: "studio_soft",
        cityVibe: "none",
        lighting: "strobe_softbox",
        mood: "Universal De-Pixelate v2.0 restoration, strict OCR safety, flat copy-stand acutance",
        wardrobe: "none",
        filmStock: "digital_raw"
      },
      amb_monochrome_luminance: {
        environment: "monochrome stone archival gallery with raking directional window light",
        timeWeather: "overcast",
        cityVibe: "none",
        lighting: "window_daylight",
        mood: "pure monochromatic sensor fidelity, zero CFA interpolation, obsidian black to pure specular white",
        wardrobe: "charcoal wool minimalist attire",
        filmStock: "digital_raw"
      }
    };

    // Backward-compatible merged dictionary
    const SCENARIOS = Object.assign({}, CAMERA_PRESETS, AMBIENT_PRESETS);
    // Aliases for legacy scenario keys
    SCENARIOS.city_paris = CAMERA_PRESETS.cam_leica_m11_reportage;
    SCENARIOS.tokyo_night = CAMERA_PRESETS.cam_leica_m6_analog_trix;
    SCENARIOS.nyc_soho = CAMERA_PRESETS.cam_sony_a7rv_macro_horology;
    SCENARIOS.london_drizzle = CAMERA_PRESETS.cam_leica_sl3_p_apo;
    SCENARIOS.milan_portico = CAMERA_PRESETS.cam_hasselblad_h6d_para;
    SCENARIOS.hotel_terrace = AMBIENT_PRESETS.amb_amalfi_terrace;
    SCENARIOS.hotel_penthouse = CAMERA_PRESETS.cam_phase_one_iq4_arch;
    SCENARIOS.hotel_lobby = AMBIENT_PRESETS.amb_paris_palace_lobby;
    SCENARIOS.hotel_bar = CAMERA_PRESETS.cam_arri_alexa_35_cooke;
    SCENARIOS.beach_dunes = CAMERA_PRESETS.cam_pentax_67_bokeh_king;
    SCENARIOS.mediterranean_cliff = AMBIENT_PRESETS.amb_mediterranean_cliff;
    SCENARIOS.nordic_fjord = AMBIENT_PRESETS.amb_nordic_fjord;
    SCENARIOS.tropical_shore = AMBIENT_PRESETS.amb_tropical_shore;
    SCENARIOS.rural_vineyard = CAMERA_PRESETS.cam_hasselblad_500cm_zeiss;
    SCENARIOS.mountain_cabin = AMBIENT_PRESETS.amb_pnw_pine_forest;
    SCENARIOS.english_country = CAMERA_PRESETS.cam_pentax_67_cotswolds;
    SCENARIOS.desert_canyon = CAMERA_PRESETS.cam_linhof_4x5_desert;
    SCENARIOS.architect_brutalist = CAMERA_PRESETS.cam_phase_one_iq4_arch;
    SCENARIOS.commercial_packshot = AMBIENT_PRESETS.amb_cosmetic_packshot;
    SCENARIOS.fashion_studio = CAMERA_PRESETS.cam_hasselblad_h6d_para;
    SCENARIOS.sculptor_atelier = CAMERA_PRESETS.cam_fujifilm_gfx100ii_reala;
    SCENARIOS.watchmaker_bench = CAMERA_PRESETS.cam_sony_a7rv_macro_horology;
    SCENARIOS.museum_gallery = CAMERA_PRESETS.cam_linhof_4x5_architectural;
    SCENARIOS.hollywood_anamorphic = CAMERA_PRESETS.cam_arri_alexa_35_anamorphic;
    SCENARIOS.commercial_billboard_copy_space = AMBIENT_PRESETS.amb_commercial_gobo_copy;
    SCENARIOS.hyperrealistic_latex_character = AMBIENT_PRESETS.amb_4d_liquid_glass;
    SCENARIOS.heavyweight_editorial_portrait = AMBIENT_PRESETS.amb_heavyweight_morphology;
    SCENARIOS.gallery_baryta_print = CAMERA_PRESETS.cam_phase_one_iq4_still;

    async function init() {
      setupDragAndDrop();
      await loadProfiles();
      if (typeof refreshVisionStatus === 'function') {
        refreshVisionStatus();
      }
      // Initialize in clean Build Your Own state so user prompts are never contaminated with residual presets
      if (document.getElementById('cameraPresetSelect')) {
        document.getElementById('cameraPresetSelect').value = 'none';
      }
      if (document.getElementById('ambientPresetSelect')) {
        document.getElementById('ambientPresetSelect').value = 'none';
      }
      if (typeof onProfileChange === 'function') {
        onProfileChange();
      }
      compile();
    }

    function openRefFileBrowser(event) {
      if (event) event.stopPropagation();
      const inp = document.getElementById('refFileInput');
      if (inp) {
        inp.value = '';
        inp.click();
      }
    }

    function setupDragAndDrop() {
      const dz = document.getElementById('refDropzone');
      if (!dz) return;
      ['dragenter', 'dragover'].forEach(evtName => {
        dz.addEventListener(evtName, (e) => {
          e.preventDefault();
          e.stopPropagation();
          dz.classList.add('dragover');
        });
      });
      dz.addEventListener('dragleave', (e) => {
        e.preventDefault();
        e.stopPropagation();
        dz.classList.remove('dragover');
      });
      dz.addEventListener('drop', (e) => {
        e.preventDefault();
        e.stopPropagation();
        dz.classList.remove('dragover');
        if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
          processSelectedImage(e.dataTransfer.files[0]);
        }
      });
      // Prevent accidental window file navigation and allow Cmd+V image paste
      window.addEventListener('dragover', (e) => e.preventDefault());
      window.addEventListener('drop', (e) => {
        if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
          e.preventDefault();
          processSelectedImage(e.dataTransfer.files[0]);
        }
      });
      window.addEventListener('paste', (e) => {
        const items = (e.clipboardData && e.clipboardData.items) || [];
        for (let i = 0; i < items.length; i++) {
          if (items[i].type && items[i].type.startsWith('image/')) {
            const pastedFile = items[i].getAsFile();
            if (pastedFile) {
              processSelectedImage(pastedFile);
              break;
            }
          }
        }
      });
    }

    function handleFileSelect(event) {
      const file = event.target.files && event.target.files[0];
      if (!file) return;
      processSelectedImage(file);
    }

    function computeMatchedAspectRatio(w, h) {
      const ratio = w / Math.max(1, h);
      if (ratio > 1.6) return "16:9";
      if (ratio > 1.35) return "3:2";
      if (ratio > 1.15) return "4:5";
      if (ratio > 0.92 && ratio < 1.08) return "1:1";
      if (ratio > 0.72) return "4:5";
      if (ratio > 0.60) return "2:3";
      return "9:16";
    }

    async function processSelectedImage(file) {
      const badge = document.getElementById('refModeBadge');
      if (badge) {
        badge.textContent = "⏳ ATTACHING IMAGE...";
        badge.style.color = "var(--accent-cyan)";
      }
      try {
        const dataUri = await new Promise((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = (e) => resolve(e.target.result);
          reader.onerror = reject;
          reader.readAsDataURL(file);
        });

        // Upload to local studio backend so Pillow inspects dimensions and saves to uploads/
        let uploadMeta = null;
        try {
          const upRes = await fetch('/api/photonqc/upload-local-image', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ filename: file.name || 'reference.png', data_url: dataUri })
          });
          if (upRes.ok) {
            uploadMeta = await upRes.json();
          }
        } catch (upErr) {
          console.warn('Backend reference upload warning:', upErr);
        }

        // Measure image dimensions via browser Image or fallback to backend Pillow dimensions
        const dims = await new Promise((resolve) => {
          const img = new Image();
          img.onload = () => resolve({ w: img.naturalWidth, h: img.naturalHeight });
          img.onerror = () => resolve({
            w: (uploadMeta && uploadMeta.width) || 1024,
            h: (uploadMeta && uploadMeta.height) || 1024
          });
          img.src = dataUri;
        });

        const w = dims.w;
        const h = dims.h;
        const matchedAr = computeMatchedAspectRatio(w, h);
        const savedPath = (uploadMeta && uploadMeta.saved_path) || file.name;
        const absPath = (uploadMeta && uploadMeta.absolute_path) || savedPath;
        const rawParts = (file.name || 'reference').split('.');
        const stem = (uploadMeta && uploadMeta.stem) || (rawParts.length > 1 ? rawParts.slice(0, -1).join('.') : rawParts[0]) || 'reference';

        refData = {
          active: true,
          filename: file.name || 'reference.png',
          saved_path: savedPath,
          absolute_path: absPath,
          file_size: file.size,
          width: w,
          height: h,
          aspect_ratio: matchedAr,
          data_uri: dataUri
        };

        const thumbEl = document.getElementById('refThumb');
        if (thumbEl) {
          thumbEl.src = uploadMeta && uploadMeta.saved_path
            ? `/api/photonqc/file?path=${encodeURIComponent(uploadMeta.saved_path)}&t=${Date.now()}`
            : dataUri;
        }
        document.getElementById('refFileName').textContent = file.name || 'reference.png';
        document.getElementById('refDimensions').textContent = `${w} × ${h} px (Est. AR: ${matchedAr})`;

        document.getElementById('dropzoneEmpty').style.display = 'none';
        document.getElementById('dropzonePreview').style.display = 'flex';
        document.getElementById('refControls').style.display = 'flex';
        updateRefBadge();

        // Pre-fill PhotonQC & Upscaler inputs with the attached reference image
        ['pqcPyrInput', 'pqcExportInput', 'pqcRestoreInput', 'pqcEvalCandidate', 'pqcCalInput', 'upscaleInputPath'].forEach(id => {
          const el = document.getElementById(id);
          if (el) el.value = savedPath;
        });
        if (document.getElementById('pqcPyrOutput')) {
          document.getElementById('pqcPyrOutput').value = `outputs/${stem}_pyramid_4x.png`;
        }

        showToast(`Loaded reference: ${file.name} (${w}×${h})`);
        debounceCompile();
      } catch (err) {
        console.error('Failed to attach reference image:', err);
        alert('Could not attach reference image: ' + err.message);
      }
    }

    function syncRefAspectRatio(event) {
      if (event) event.stopPropagation();
      if (!refData || !refData.aspect_ratio) return;
      document.getElementById('aspectSelect').value = refData.aspect_ratio;
      showToast(`Rig aspect ratio synced to ${refData.aspect_ratio}`);
      debounceCompile();
    }

    function clearRefImage(event) {
      if (event) event.stopPropagation();
      refData = null;
      document.getElementById('refFileInput').value = '';
      document.getElementById('dropzoneEmpty').style.display = 'block';
      document.getElementById('dropzonePreview').style.display = 'none';
      document.getElementById('refControls').style.display = 'none';
      updateRefBadge();
      showToast("Reference image removed");
      debounceCompile();
    }

    function setRefMode(mode) {
      activeRefMode = mode;
      document.getElementById('btnModeRestore').classList.toggle('active', mode === 'restore');
      const btnSeq = document.getElementById('btnModeSequentialRecon');
      if (btnSeq) btnSeq.classList.toggle('active', mode === 'sequential_recon');
      document.getElementById('btnModeTransform').classList.toggle('active', mode === 'transform');
      const btnOut = document.getElementById('btnModeOutpaint');
      if (btnOut) btnOut.classList.toggle('active', mode === 'outpaint');
      const btnDepix = document.getElementById('btnModeDepixelate');
      if (btnDepix) btnDepix.classList.toggle('active', mode === 'depixelate');
      const btnProd = document.getElementById('btnModeProduct');
      if (btnProd) btnProd.classList.toggle('active', mode === 'product');
      const prodPanel = document.getElementById('productFidelityPanel');
      if (prodPanel) prodPanel.style.display = (mode === 'product') ? 'block' : 'none';
      const seqPanel = document.getElementById('seqReconPanel');
      if (seqPanel) seqPanel.style.display = (mode === 'sequential_recon') ? 'block' : 'none';

      const slider = document.getElementById('fidelitySlider');
      if ((mode === 'restore' || mode === 'depixelate' || mode === 'product' || mode === 'sequential_recon') && parseInt(slider.value, 10) < 90) {
        slider.value = 95;
      } else if (mode === 'outpaint') {
        slider.value = 95;
      } else if (mode === 'transform' && parseInt(slider.value, 10) > 90) {
        slider.value = 85;
      }

      if (mode === 'sequential_recon') {
        const profSel = document.getElementById('profileSelect');
        if (profSel) {
          for (let opt of profSel.options) {
            if (opt.value === 'fujifilm_gfx100ii') {
              profSel.value = 'fujifilm_gfx100ii';
              if (typeof onProfileChange === 'function') onProfileChange();
              break;
            }
          }
        }
      } else if (mode === 'depixelate') {
        const profSel = document.getElementById('profileSelect');
        if (profSel) {
          for (let opt of profSel.options) {
            if (opt.value === 'fujifilm_gfx100rf') {
              profSel.value = 'fujifilm_gfx100rf';
              if (typeof onProfileChange === 'function') onProfileChange();
              break;
            }
          }
        }
      } else if (mode === 'product') {
        const profSel = document.getElementById('profileSelect');
        if (profSel) {
          for (let opt of profSel.options) {
            if (opt.value === 'phase_one_iq4') {
              profSel.value = 'phase_one_iq4';
              if (typeof onProfileChange === 'function') onProfileChange();
              break;
            }
          }
        }
      }

      onFidelitySliderChange();
      updateRefBadge();
      debounceCompile();
    }

    function enableProductLockDirect() {
      const controls = document.getElementById('refControls');
      if (controls) controls.style.display = 'flex';
      setRefMode('product');
      showToast("Activated 100% Commercial SKU Approval Gate");
    }

    function onFidelitySliderChange() {
      const val = parseInt(document.getElementById('fidelitySlider').value, 10);
      let label = "Extreme Anti-Drift";
      if (val >= 98) label = "Absolute 1:1 Identity Lock";
      else if (val >= 90) label = "Extreme Anti-Drift";
      else if (val >= 75) label = "High Fidelity";
      else label = "Flexible Adaptation";

      document.getElementById('fidelityVal').textContent = `${val}% (${label})`;
      debounceCompile();
    }

    function updateRefBadge() {
      const badge = document.getElementById('refModeBadge');
      if (!refData || !refData.active) {
        if (activeRefMode === 'product') {
          badge.textContent = "ACTIVE // 100% COMMERCIAL SKU GATE";
          badge.style.color = "var(--accent-amber)";
        } else if (activeRefMode === 'sequential_recon') {
          badge.textContent = "ACTIVE // SEQUENTIAL RECON-TO-4X ORCHESTRATOR";
          badge.style.color = "var(--accent-cyan)";
        } else {
          badge.textContent = "NO IMAGE ATTACHED";
          badge.style.color = "var(--text-muted)";
        }
      } else if (activeRefMode === 'sequential_recon') {
        badge.textContent = "ACTIVE // SEQUENTIAL RECON-TO-4X ORCHESTRATOR";
        badge.style.color = "var(--accent-cyan)";
      } else if (activeRefMode === 'depixelate') {
        badge.textContent = "ACTIVE // GFX100RF 102MP DE-PIXELATE";
        badge.style.color = "var(--accent-rose)";
      } else if (activeRefMode === 'restore') {
        badge.textContent = "ACTIVE // 1:1 RESTORE & REMASTER";
        badge.style.color = "var(--accent-cyan)";
      } else if (activeRefMode === 'outpaint') {
        badge.textContent = "ACTIVE // FULL-BODY OUTPAINT";
        badge.style.color = "var(--accent-amber)";
      } else if (activeRefMode === 'product') {
        badge.textContent = "ACTIVE // 100% COMMERCIAL SKU GATE";
        badge.style.color = "var(--accent-amber)";
      } else {
        badge.textContent = "ACTIVE // RE-SHOOT & ADAPT";
        badge.style.color = "var(--accent-blue)";
      }
    }

    async function loadProfiles() {
      try {
        const res = await fetch('/api/profiles');
        availableProfiles = await res.json();
        const select = document.getElementById('profileSelect');
        select.innerHTML = '';
        availableProfiles.forEach(p => {
          const opt = document.createElement('option');
          opt.value = p.id;
          opt.textContent = `${p.title} // ${p.sensor || p.id}`;
          select.appendChild(opt);
        });
        document.getElementById('rigStatusReadout').textContent = `${availableProfiles.length} HARDWARE RIGS READY`;
      } catch (err) {
        console.error("Failed to load profiles:", err);
      }
    }

    function syncLegacyCityVibe(val) {
      if (!val) return;
      const cityMap = {
        paris: 'eur_paris',
        tokyo: 'asia_tokyo',
        nyc: 'usa_nyc',
        london: 'eur_london',
        milan: 'eur_milan',
        mediterranean: 'eur_santorini',
        scandinavia: 'eur_stockholm'
      };
      const vibeMap = {
        paris: 'haussmann',
        tokyo: 'narrow_neon_alleys',
        nyc: 'cast_iron_soho',
        london: 'georgian_brick',
        milan: 'classical_marble',
        mediterranean: 'mediterranean_whitewash',
        scandinavia: 'nordic_minimalist'
      };
      if (document.getElementById('countryCitySelect') && cityMap[val]) {
        document.getElementById('countryCitySelect').value = cityMap[val];
      }
      if (document.getElementById('geographicVibeSelect') && vibeMap[val]) {
        document.getElementById('geographicVibeSelect').value = vibeMap[val];
      }
      if (document.getElementById('cityVibeSelect')) {
        document.getElementById('cityVibeSelect').value = val;
      }
    }

    let currentRigRecommendations = [];

    async function runRigAdvisor() {
      const inputEl = document.getElementById('scenarioPromptInput');
      const promptText = inputEl ? inputEl.value.trim() : '';
      if (!promptText) {
        alert("Please enter a scene prompt first (e.g. 'Master watchmaker assembling gears under raking afternoon light').");
        if (inputEl) inputEl.focus();
        return;
      }

      const btn = document.getElementById('btnRunAdvisor');
      const btnText = document.getElementById('btnAdvisorText');
      const originalText = btnText ? btnText.textContent : '⚡ Recommend Rigs';
      if (btnText) btnText.textContent = '⏳ Analyzing...';
      if (btn) btn.disabled = true;

      try {
        const res = await fetch('/api/recommend-rigs', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            prompt: promptText,
            target: typeof activeTarget !== 'undefined' ? activeTarget : 'flux',
            num_recommendations: 3
          })
        });

        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();
        currentRigRecommendations = data.recommendations || [];
        renderRigAdvisorCards(currentRigRecommendations, promptText);
      } catch (err) {
        console.error("Rig Advisor error:", err);
        alert("Failed to analyze prompt & recommend rigs: " + err.message);
      } finally {
        if (btnText) btnText.textContent = originalText;
        if (btn) btn.disabled = false;
      }
    }

    function renderRigAdvisorCards(recs, promptText) {
      const container = document.getElementById('rigAdvisorContainer');
      const cardsEl = document.getElementById('advisorCardsContainer');
      if (!container || !cardsEl) return;

      if (!recs || recs.length === 0) {
        container.style.display = 'none';
        return;
      }

      cardsEl.innerHTML = '';
      const tierClasses = ['advisor-card-rank-1', 'advisor-card-rank-2', 'advisor-card-rank-3'];
      const badgeClasses = ['tier-gold', 'tier-silver', 'tier-bronze'];
      const rankIcons = ['🥇', '🥈', '🥉'];

      recs.forEach((rec, idx) => {
        const card = document.createElement('div');
        card.className = `advisor-card ${tierClasses[idx] || 'advisor-card-rank-1'}`;

        const qgate = rec.quality_gate || {};
        const qSummary = qgate.summary || '✓ Anti-Drift: 100% Intent Preserved | ✓ Zero Artists';

        card.innerHTML = `
          <div class="advisor-card-header">
            <span class="advisor-tier-badge ${badgeClasses[idx] || 'tier-gold'}">
              ${rankIcons[idx] || '🎯'} ${rec.tier_name || `Recommendation ${idx + 1}`}
            </span>
            <span style="font-size: 0.68rem; font-family: var(--font-mono); color: var(--text-muted);">
              SCORE: ${qgate.overall_score || 98}/100
            </span>
          </div>
          <div class="advisor-card-title">${rec.camera_name}</div>
          <div class="advisor-specs-grid">
            <div class="advisor-spec-pill">
              <strong>🔍 Matched Lens</strong>
              ${rec.lens}
            </div>
            <div class="advisor-spec-pill">
              <strong>⭕ Aperture / DOF</strong>
              ${rec.aperture}
            </div>
            <div class="advisor-spec-pill">
              <strong>💡 Calibrated Light</strong>
              ${rec.lighting_key ? rec.lighting_key.replace(/_/g, ' ').toUpperCase() : 'STUDIO'}
            </div>
            <div class="advisor-spec-pill">
              <strong>📐 Aspect Ratio</strong>
              ${rec.aspect_ratio} (${rec.aspect_ratio === '4:5' ? 'Portrait' : rec.aspect_ratio === '16:9' ? 'Cinematic' : rec.aspect_ratio === '1:1' ? 'Square' : 'Standard'})
            </div>
          </div>
          <div>
            <div style="font-size: 0.65rem; text-transform: uppercase; font-weight: 700; color: #94a3b8; margin-bottom: 0.2rem; letter-spacing: 0.04em;">
              ✨ Enhanced Scene:
            </div>
            <div class="advisor-scene-box">${rec.enhanced_scene}</div>
          </div>
          ${rec.compiled_prompt ? `
          <div>
            <div style="font-size: 0.65rem; text-transform: uppercase; font-weight: 700; color: #34d399; margin-bottom: 0.2rem; letter-spacing: 0.04em;">
              🎯 Ready Prompt (${(rec.compiled_target || 'flux').toUpperCase()}):
            </div>
            <div class="advisor-scene-box" style="max-height: 115px; overflow-y: auto; font-family: var(--font-mono); font-size: 0.68rem;">${rec.compiled_prompt.replace(/</g, '&lt;')}</div>
          </div>` : ''}
          <div class="advisor-rationale-box">
            💡 ${rec.rationale}
          </div>
          <div class="advisor-gate-telemetry">
            ${qSummary}
          </div>
          <div class="advisor-card-actions">
            <button type="button" class="btn-apply-compile" onclick="applyRigRecommendation(${idx}, true)">
              <span>⚡ Apply &amp; Compile</span>
            </button>
            <button type="button" class="btn-apply-form" onclick="applyRigRecommendation(${idx}, false)">
              <span>📋 Apply to Form</span>
            </button>
            ${rec.compiled_prompt ? `
            <button type="button" class="btn-apply-form" style="border-color: rgba(16,185,129,0.5); color: var(--accent-green);" onclick="copyRecCompiledPrompt(${idx})">
              <span>📄 Copy Prompt</span>
            </button>` : ''}
          </div>
        `;
        cardsEl.appendChild(card);
      });

      container.style.display = 'flex';
      container.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

    function closeRigAdvisor() {
      const container = document.getElementById('rigAdvisorContainer');
      if (container) container.style.display = 'none';
    }

    function copyRecCompiledPrompt(index) {
      const rec = currentRigRecommendations[index];
      if (!rec) return;
      const text = rec.compiled_unified_prompt || rec.compiled_prompt || rec.enhanced_scene || '';
      if (!text) return;
      navigator.clipboard.writeText(text).then(() => {
        showToast('Copied compiled prompt for ' + (rec.camera_name || 'Camera Option ' + (index + 1)));
      });
    }

    async function refreshVisionStatus() {
      const badge = document.getElementById('visionAdvisorStatusBadge');
      const sel = document.getElementById('visionModelSelect');
      try {
        const res = await fetch('/api/vision/status');
        if (!res.ok) return;
        const st = await res.json();
        if (sel) {
          const prev = sel.value;
          sel.innerHTML = '';
          const vmodels = st.vision_models || [];
          if (vmodels.length === 0) {
            const opt = document.createElement('option');
            opt.value = '';
            opt.textContent = st.ollama_reachable ? 'No Vision Model Yet (Pulling / Install)' : 'Ollama Offline';
            sel.appendChild(opt);
          } else {
            vmodels.forEach((m, idx) => {
              const opt = document.createElement('option');
              opt.value = m;
              opt.textContent = idx === 0 ? `${m} (Recommended)` : m;
              sel.appendChild(opt);
            });
            if (prev && vmodels.includes(prev)) sel.value = prev;
          }
        }
        if (badge) {
          if (!st.ollama_reachable) {
            badge.textContent = 'Ollama Offline';
            badge.style.color = '#f87171';
          } else if (st.ready) {
            badge.textContent = `${st.recommended_model}: READY`;
            badge.style.color = 'var(--accent-green)';
          } else {
            badge.textContent = `Ollama Online (Waiting for ${st.preferred_default})`;
            badge.style.color = 'var(--accent-amber)';
          }
        }
      } catch (e) {
        if (badge) {
          badge.textContent = 'Vision Check Error';
          badge.style.color = '#f87171';
        }
      }
    }

    async function runVisionPromptAdvisor() {
      if (!refData || (!refData.saved_path && !refData.data_uri)) {
        alert('Please attach or paste a reference photo first.');
        return;
      }
      const btn = document.getElementById('btnRunVisionAdvisor');
      const btnTxt = document.getElementById('btnVisionAdvisorText');
      const summaryBox = document.getElementById('visionSummaryBox');
      const goalVal = document.getElementById('visionGoalInput') ? document.getElementById('visionGoalInput').value.trim() : '';
      const modelVal = document.getElementById('visionModelSelect') ? document.getElementById('visionModelSelect').value : '';
      const isLean = document.getElementById('chkLeanMode') ? document.getElementById('chkLeanMode').checked : false;
      const origLabel = btnTxt ? btnTxt.textContent : '👁️ Analyze Photo → Prompt + 3 Cameras';

      if (btn) btn.disabled = true;
      if (btnTxt) btnTxt.textContent = '⏳ Reading photo locally (~15-35s)...';
      if (summaryBox) {
        summaryBox.style.display = 'block';
        summaryBox.textContent = 'Running local Ollama vision inspection (RAM auto-unloads immediately after completion)...';
      }

      try {
        const res = await fetch('/api/vision/analyze', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            image_path: refData.saved_path || null,
            data_url: refData.saved_path ? null : refData.data_uri,
            user_goal: goalVal,
            model: modelVal || null,
            target: typeof activeTarget !== 'undefined' ? activeTarget : 'flux',
            lean_mode: isLean,
            num_recommendations: 3
          })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Vision analysis failed');

        if (summaryBox) {
          summaryBox.style.display = 'block';
          const esc = (v) => String(v || '').replace(/</g, '&lt;');
          summaryBox.innerHTML =
            `<div><strong style="color:var(--accent-green);">Model:</strong> ${esc(data.model_used)} (RAM unloaded)</div>` +
            (data.observed_subject ? `<div style="margin-top:3px;"><strong style="color:#94a3b8;">Observed Subject:</strong> ${esc(data.observed_subject)}</div>` : '') +
            `<div style="margin-top:3px;"><strong style="color:var(--accent-cyan);">Generated Base Prompt:</strong> ${esc(data.transformed_scene)}</div>`;
        }

        // Populate form fields cleanly with the generated scene & switch to Subject + Prompt if user requested a transformation
        if (document.getElementById('subjectInput')) document.getElementById('subjectInput').value = data.transformed_scene || '';
        if (document.getElementById('scenarioPromptInput')) document.getElementById('scenarioPromptInput').value = data.transformed_scene || '';
        if (document.getElementById('environmentInput') && data.environment) document.getElementById('environmentInput').value = data.environment;
        if (document.getElementById('wardrobeInput') && data.wardrobe) document.getElementById('wardrobeInput').value = data.wardrobe;
        if (document.getElementById('moodInput') && data.mood) document.getElementById('moodInput').value = data.mood;
        if (goalVal && typeof setRefMode === 'function') {
          setRefMode('transform');
        }

        currentRigRecommendations = data.recommendations || [];
        renderRigAdvisorCards(currentRigRecommendations, data.transformed_scene || goalVal);
        if (typeof compile === 'function') compile();
        showToast('👁️ Generated base prompt + 3 calibrated camera options!');
      } catch (err) {
        console.error('Vision advisor error:', err);
        if (summaryBox) {
          summaryBox.style.display = 'block';
          summaryBox.innerHTML = `<span style="color:#f87171;">❌ ${String(err.message || err).replace(/</g, '&lt;')}</span>`;
        }
        refreshVisionStatus();
      } finally {
        if (btn) btn.disabled = false;
        if (btnTxt) btnTxt.textContent = origLabel;
      }
    }

    function applyRigRecommendation(index, compileNow) {
      const rec = currentRigRecommendations[index];
      if (!rec) return;

      // 0. Clean-slate purge of all lingering/stale scene inputs and preset overrides
      if (document.getElementById('cameraPresetSelect')) document.getElementById('cameraPresetSelect').value = 'none';
      if (document.getElementById('ambientPresetSelect')) document.getElementById('ambientPresetSelect').value = 'none';
      if (document.getElementById('scenarioSelect')) document.getElementById('scenarioSelect').value = 'none';

      if (document.getElementById('environmentInput')) document.getElementById('environmentInput').value = '';
      if (document.getElementById('wardrobeInput')) document.getElementById('wardrobeInput').value = '';
      if (document.getElementById('moodInput')) document.getElementById('moodInput').value = '';
      if (document.getElementById('timeWeatherSelect')) document.getElementById('timeWeatherSelect').value = 'auto';
      if (document.getElementById('countryCitySelect')) document.getElementById('countryCitySelect').value = 'none';
      if (document.getElementById('geographicVibeSelect')) document.getElementById('geographicVibeSelect').value = 'none';
      if (document.getElementById('cityVibeSelect')) document.getElementById('cityVibeSelect').value = 'none';
      lastInjectedCity = null;
      lastInjectedVibe = null;

      if (document.getElementById('productCropInput')) document.getElementById('productCropInput').value = '';
      if (document.getElementById('skuColorInput')) document.getElementById('skuColorInput').value = '';
      if (document.getElementById('capGeometryInput')) document.getElementById('capGeometryInput').value = '';
      if (document.getElementById('labelKerningInput')) document.getElementById('labelKerningInput').value = '';
      if (document.getElementById('materialFinishInput')) document.getElementById('materialFinishInput').value = '';
      if (document.getElementById('seamsInput')) document.getElementById('seamsInput').value = '';

      if (document.getElementById('chkHandLock')) document.getElementById('chkHandLock').checked = false;
      if (document.getElementById('gripTypeSelect')) document.getElementById('gripTypeSelect').value = 'default';
      if (document.getElementById('handDetailsInput')) document.getElementById('handDetailsInput').value = '';

      if (document.getElementById('chkAnamorphic')) document.getElementById('chkAnamorphic').checked = false;
      if (document.getElementById('squeezeSelect')) document.getElementById('squeezeSelect').value = 'default';
      if (document.getElementById('streakFlareSelect')) document.getElementById('streakFlareSelect').value = 'none';
      if (document.getElementById('irisBladesSelect')) document.getElementById('irisBladesSelect').value = 'default';

      if (document.getElementById('goboSelect')) document.getElementById('goboSelect').value = 'none';
      if (document.getElementById('gripModifierSelect')) document.getElementById('gripModifierSelect').value = 'none';
      if (document.getElementById('lightingRatioSelect')) document.getElementById('lightingRatioSelect').value = 'default';
      if (document.getElementById('copySpaceSelect')) document.getElementById('copySpaceSelect').value = 'none';
      if (document.getElementById('adSafeZoneSelect')) document.getElementById('adSafeZoneSelect').value = 'none';

      if (document.getElementById('bodyVolumeInput')) document.getElementById('bodyVolumeInput').value = '';
      if (document.getElementById('weightLbInput')) document.getElementById('weightLbInput').value = '';

      if (document.getElementById('materialStyleSelect')) document.getElementById('materialStyleSelect').value = 'none';
      if (document.getElementById('bgStyleSelect')) document.getElementById('bgStyleSelect').value = 'default';
      if (document.getElementById('chkVolumetric4D')) document.getElementById('chkVolumetric4D').checked = false;
      if (document.getElementById('chkRemoveText')) document.getElementById('chkRemoveText').checked = false;
      if (document.getElementById('paperProfileSelect')) document.getElementById('paperProfileSelect').value = 'none';
      if (document.getElementById('printSizeSelect')) document.getElementById('printSizeSelect').value = 'default';
      if (document.getElementById('chkPolicySafe')) document.getElementById('chkPolicySafe').checked = false;
      if (document.getElementById('probeSelect')) document.getElementById('probeSelect').value = 'none';
      if (document.getElementById('minMbInput')) document.getElementById('minMbInput').value = '';
      if (document.getElementById('skinLightingSelect')) document.getElementById('skinLightingSelect').value = 'none';

      if (document.getElementById('cctInput')) document.getElementById('cctInput').value = '';
      if (document.getElementById('luxInput')) document.getElementById('luxInput').value = '';
      if (document.getElementById('criInput')) document.getElementById('criInput').value = '';
      if (document.getElementById('wallSurroundInput')) document.getElementById('wallSurroundInput').value = '';
      if (document.getElementById('galleryZoneInput')) document.getElementById('galleryZoneInput').value = '';
      if (document.getElementById('anchorIdInput')) document.getElementById('anchorIdInput').value = '';

      if (document.getElementById('filterSelect')) document.getElementById('filterSelect').value = 'none';
      if (document.getElementById('shutterSelect')) document.getElementById('shutterSelect').value = 'auto';

      document.querySelectorAll('.pill-btn').forEach(b => b.classList.remove('active'));

      // 1. Set Hardware Profile
      const profSelect = document.getElementById('profileSelect');
      if (profSelect && rec.profile_id) {
        profSelect.value = rec.profile_id;
        onProfileChange();
      }

      // 2. Set Lens
      if (rec.lens) {
        const lensSelect = document.getElementById('lensSelect');
        const customLensInput = document.getElementById('customLensInput');
        const targetPrefix = rec.lens.split(" (")[0].toLowerCase();
        let matched = false;
        if (lensSelect) {
          for (let i = 0; i < lensSelect.options.length; i++) {
            if (lensSelect.options[i].text.toLowerCase().includes(targetPrefix) ||
                lensSelect.options[i].value.toLowerCase().includes(targetPrefix)) {
              lensSelect.selectedIndex = i;
              matched = true;
              break;
            }
          }
        }
        if (!matched && customLensInput) {
          customLensInput.value = rec.lens;
        } else if (matched && customLensInput) {
          customLensInput.value = '';
        }
      }

      // 3. Set Aperture
      if (rec.aperture && typeof setAperture === 'function') {
        setAperture(rec.aperture);
      }

      // 4. Set Subject, Framing & Environment
      const subjectInput = document.getElementById('subjectInput');
      if (subjectInput) {
        subjectInput.value = rec.clean_scene || rec.enhanced_scene;
      }
      const scenarioPromptInput = document.getElementById('scenarioPromptInput');
      if (scenarioPromptInput) {
        scenarioPromptInput.value = rec.clean_scene || rec.enhanced_scene;
      }
      const framingInput = document.getElementById('framingInput');
      if (framingInput && rec.framing) {
        framingInput.value = rec.framing;
      }
      const environmentInput = document.getElementById('environmentInput');
      if (environmentInput && rec.extracted_environment) {
        environmentInput.value = rec.extracted_environment;
      }

      // 5. Set Lighting
      const lightingSelect = document.getElementById('lightingSelect');
      if (lightingSelect && rec.lighting_key) {
        for (let i = 0; i < lightingSelect.options.length; i++) {
          if (lightingSelect.options[i].value === rec.lighting_key) {
            lightingSelect.selectedIndex = i;
            break;
          }
        }
      }

      // 6. Set Aspect Ratio
      const aspectSelect = document.getElementById('aspectSelect');
      if (aspectSelect && rec.aspect_ratio) {
        for (let i = 0; i < aspectSelect.options.length; i++) {
          if (aspectSelect.options[i].value === rec.aspect_ratio) {
            aspectSelect.selectedIndex = i;
            break;
          }
        }
      }

      // 7. Set Film Stock
      const filmStockSelect = document.getElementById('filmStockSelect');
      if (filmStockSelect && rec.film_stock) {
        for (let i = 0; i < filmStockSelect.options.length; i++) {
          if (filmStockSelect.options[i].value === rec.film_stock) {
            filmStockSelect.selectedIndex = i;
            break;
          }
        }
      }

      // 8. Set Skin Lighting if present
      if (rec.skin_lighting && document.getElementById('skinLightingSelect')) {
        document.getElementById('skinLightingSelect').value = rec.skin_lighting;
      }

      // 9. If compileNow is true, execute compilation and scroll to output
      if (compileNow && typeof compile === 'function') {
        compile();
        const outPane = document.querySelector('.output-pane') || document.getElementById('positiveOutput');
        if (outPane) {
          outPane.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
        showToast("⚡ Applied & Compiled " + (rec.tier_name || "Rig") + "!");
      } else {
        showToast("📋 Applied " + (rec.tier_name || "Rig") + " to form controls.");
        const formEl = document.getElementById('subjectInput');
        if (formEl) {
          formEl.scrollIntoView({ behavior: 'smooth', block: 'center' });
        }
      }
    }

    function onCameraPresetSelectChange() {
      const select = document.getElementById('cameraPresetSelect');
      const val = select ? select.value : 'none';

      if (val === 'none') {
        return;
      }

      const c = CAMERA_PRESETS[val];
      if (!c) return;

      // 1. Switch Profile
      if (c.profile) {
        document.getElementById('profileSelect').value = c.profile;
        onProfileChange();
      }

      // 2. Select Lens
      if (c.lens) {
        const lensSelect = document.getElementById('lensSelect');
        const targetLensPrefix = c.lens.split(" (")[0].toLowerCase();
        let matched = false;
        for (let i = 0; i < lensSelect.options.length; i++) {
          if (lensSelect.options[i].text.toLowerCase().includes(targetLensPrefix) ||
              lensSelect.options[i].value.toLowerCase().includes(targetLensPrefix)) {
            lensSelect.selectedIndex = i;
            matched = true;
            break;
          }
        }
        if (!matched && document.getElementById('customLensInput')) {
          document.getElementById('customLensInput').value = c.lens;
        } else if (matched && document.getElementById('customLensInput')) {
          document.getElementById('customLensInput').value = '';
        }
      }

      // 3. Populate camera-tailored subject & framing
      if (c.subject) {
        document.getElementById('subjectInput').value = c.subject;
        if (document.getElementById('scenarioPromptInput')) {
          document.getElementById('scenarioPromptInput').value = c.subject;
        }
      }
      if (c.framing) document.getElementById('framingInput').value = c.framing;

      // 4. If ambient style is not set, provide sensible default environment from camera preset
      const ambSelect = document.getElementById('ambientPresetSelect');
      if (!ambSelect || ambSelect.value === 'none') {
        if (c.environment) document.getElementById('environmentInput').value = c.environment;
        if (c.wardrobe) document.getElementById('wardrobeInput').value = c.wardrobe;
        if (c.mood) document.getElementById('moodInput').value = c.mood;
        if (c.timeWeather) document.getElementById('timeWeatherSelect').value = c.timeWeather;
        if (c.countryCity && document.getElementById('countryCitySelect')) document.getElementById('countryCitySelect').value = c.countryCity;
        if (c.geographicVibe && document.getElementById('geographicVibeSelect')) document.getElementById('geographicVibeSelect').value = c.geographicVibe;
        if (c.cityVibe) syncLegacyCityVibe(c.cityVibe);
        if (c.lighting) document.getElementById('lightingSelect').value = c.lighting;
        if (c.filmStock) document.getElementById('filmStockSelect').value = c.filmStock;
      }

      // 5. Special camera features
      if (document.getElementById('skinLightingSelect')) {
        document.getElementById('skinLightingSelect').value = c.skinLighting || 'none';
      }
      if (c.shutter && document.getElementById('shutterSelect')) {
        document.getElementById('shutterSelect').value = c.shutter;
      }
      if (c.anamorphic !== undefined && document.getElementById('chkAnamorphic')) {
        document.getElementById('chkAnamorphic').checked = !!c.anamorphic;
        if (c.squeeze) document.getElementById('squeezeSelect').value = c.squeeze;
        if (c.streakFlare) document.getElementById('streakFlareSelect').value = c.streakFlare;
        if (c.irisBlades) document.getElementById('irisBladesSelect').value = c.irisBlades;
      }
      if (c.aspectRatio && document.getElementById('aspectSelect')) {
        document.getElementById('aspectSelect').value = c.aspectRatio;
      }
      if (c.paperProfile && document.getElementById('paperProfileSelect')) {
        document.getElementById('paperProfileSelect').value = c.paperProfile;
      }
      if (c.printSize && document.getElementById('printSizeSelect')) {
        document.getElementById('printSizeSelect').value = c.printSize;
      }

      setAperture(c.aperture || 'f/2.8');
      debounceCompile();
    }

    function onAmbientPresetSelectChange() {
      const select = document.getElementById('ambientPresetSelect');
      const val = select ? select.value : 'none';

      if (val === 'none') {
        return;
      }

      const a = AMBIENT_PRESETS[val];
      if (!a) return;

      if (a.environment) document.getElementById('environmentInput').value = a.environment;
      if (a.wardrobe) document.getElementById('wardrobeInput').value = a.wardrobe;
      if (a.mood) document.getElementById('moodInput').value = a.mood;
      if (a.timeWeather) document.getElementById('timeWeatherSelect').value = a.timeWeather;
      if (a.countryCity && document.getElementById('countryCitySelect')) document.getElementById('countryCitySelect').value = a.countryCity;
      if (a.geographicVibe && document.getElementById('geographicVibeSelect')) document.getElementById('geographicVibeSelect').value = a.geographicVibe;
      if (a.cityVibe) syncLegacyCityVibe(a.cityVibe);
      if (a.lighting) document.getElementById('lightingSelect').value = a.lighting;
      if (a.filmStock) document.getElementById('filmStockSelect').value = a.filmStock;

      debounceCompile();
    }

    function onScenarioSelectChange(customKey) {
      const val = customKey || (document.getElementById('scenarioSelect') ? document.getElementById('scenarioSelect').value : 'none');
      if (val === 'none') {
        clearToSurprise();
        return;
      }
      if (CAMERA_PRESETS[val]) {
        if (document.getElementById('cameraPresetSelect')) document.getElementById('cameraPresetSelect').value = val;
        onCameraPresetSelectChange();
        return;
      }
      if (AMBIENT_PRESETS[val]) {
        if (document.getElementById('ambientPresetSelect')) document.getElementById('ambientPresetSelect').value = val;
        onAmbientPresetSelectChange();
        return;
      }
      const s = SCENARIOS[val];
      if (!s) return;
      if (s.profile) {
        document.getElementById('profileSelect').value = s.profile;
        onProfileChange();
      }
      if (s.subject) {
        document.getElementById('subjectInput').value = s.subject;
        if (document.getElementById('scenarioPromptInput')) {
          document.getElementById('scenarioPromptInput').value = s.subject;
        }
      }
      if (s.framing) document.getElementById('framingInput').value = s.framing;
      if (s.environment) document.getElementById('environmentInput').value = s.environment;
      if (s.wardrobe) document.getElementById('wardrobeInput').value = s.wardrobe;
      if (s.mood) document.getElementById('moodInput').value = s.mood;
      if (s.timeWeather) document.getElementById('timeWeatherSelect').value = s.timeWeather;
      if (s.countryCity && document.getElementById('countryCitySelect')) document.getElementById('countryCitySelect').value = s.countryCity;
      if (s.geographicVibe && document.getElementById('geographicVibeSelect')) document.getElementById('geographicVibeSelect').value = s.geographicVibe;
      if (s.cityVibe) syncLegacyCityVibe(s.cityVibe);
      if (s.lighting) document.getElementById('lightingSelect').value = s.lighting;
      if (s.filmStock) document.getElementById('filmStockSelect').value = s.filmStock;
      if (s.aperture) setAperture(s.aperture);
      debounceCompile();
    }

    function clearToSurprise() {
      if (document.getElementById('cameraPresetSelect')) document.getElementById('cameraPresetSelect').value = 'none';
      if (document.getElementById('ambientPresetSelect')) document.getElementById('ambientPresetSelect').value = 'none';
      if (document.getElementById('scenarioSelect')) document.getElementById('scenarioSelect').value = 'none';
      if (document.getElementById('scenarioPromptInput')) document.getElementById('scenarioPromptInput').value = '';
      document.getElementById('subjectInput').value = '';
      document.getElementById('environmentInput').value = '';
      document.getElementById('wardrobeInput').value = '';
      document.getElementById('moodInput').value = '';
      document.getElementById('framingInput').value = '';
      document.getElementById('timeWeatherSelect').value = 'auto';
      if (document.getElementById('countryCitySelect')) document.getElementById('countryCitySelect').value = 'none';
      if (document.getElementById('geographicVibeSelect')) document.getElementById('geographicVibeSelect').value = 'none';
      if (document.getElementById('cityVibeSelect')) document.getElementById('cityVibeSelect').value = 'none';
      lastInjectedCity = null;
      lastInjectedVibe = null;
      if (document.getElementById('productCropInput')) document.getElementById('productCropInput').value = '';
      if (document.getElementById('skuColorInput')) document.getElementById('skuColorInput').value = '';
      if (document.getElementById('capGeometryInput')) document.getElementById('capGeometryInput').value = '';
      if (document.getElementById('labelKerningInput')) document.getElementById('labelKerningInput').value = '';
      if (document.getElementById('materialFinishInput')) document.getElementById('materialFinishInput').value = '';
      if (document.getElementById('seamsInput')) document.getElementById('seamsInput').value = '';

      if (document.getElementById('chkHandLock')) document.getElementById('chkHandLock').checked = false;
      if (document.getElementById('gripTypeSelect')) document.getElementById('gripTypeSelect').value = 'default';
      if (document.getElementById('handDetailsInput')) document.getElementById('handDetailsInput').value = '';

      if (document.getElementById('chkAnamorphic')) document.getElementById('chkAnamorphic').checked = false;
      if (document.getElementById('squeezeSelect')) document.getElementById('squeezeSelect').value = 'default';
      if (document.getElementById('streakFlareSelect')) document.getElementById('streakFlareSelect').value = 'none';
      if (document.getElementById('irisBladesSelect')) document.getElementById('irisBladesSelect').value = 'default';

      if (document.getElementById('goboSelect')) document.getElementById('goboSelect').value = 'none';
      if (document.getElementById('gripModifierSelect')) document.getElementById('gripModifierSelect').value = 'none';
      if (document.getElementById('lightingRatioSelect')) document.getElementById('lightingRatioSelect').value = 'default';
      if (document.getElementById('copySpaceSelect')) document.getElementById('copySpaceSelect').value = 'none';
      if (document.getElementById('adSafeZoneSelect')) document.getElementById('adSafeZoneSelect').value = 'none';

      if (document.getElementById('bodyVolumeInput')) document.getElementById('bodyVolumeInput').value = '';
      if (document.getElementById('weightLbInput')) document.getElementById('weightLbInput').value = '';
      if (document.getElementById('materialStyleSelect')) document.getElementById('materialStyleSelect').value = 'none';
      if (document.getElementById('bgStyleSelect')) document.getElementById('bgStyleSelect').value = 'default';
      if (document.getElementById('chkVolumetric4D')) document.getElementById('chkVolumetric4D').checked = false;
      if (document.getElementById('chkRemoveText')) document.getElementById('chkRemoveText').checked = false;
      if (document.getElementById('paperProfileSelect')) document.getElementById('paperProfileSelect').value = 'none';
      if (document.getElementById('printSizeSelect')) document.getElementById('printSizeSelect').value = 'default';
      if (document.getElementById('chkPolicySafe')) document.getElementById('chkPolicySafe').checked = false;
      if (document.getElementById('probeSelect')) document.getElementById('probeSelect').value = 'none';
      if (document.getElementById('minMbInput')) document.getElementById('minMbInput').value = '';
      if (document.getElementById('skinLightingSelect')) document.getElementById('skinLightingSelect').value = 'none';

      if (document.getElementById('cctInput')) document.getElementById('cctInput').value = '';
      if (document.getElementById('luxInput')) document.getElementById('luxInput').value = '';
      if (document.getElementById('criInput')) document.getElementById('criInput').value = '';
      if (document.getElementById('wallSurroundInput')) document.getElementById('wallSurroundInput').value = '';
      if (document.getElementById('galleryZoneInput')) document.getElementById('galleryZoneInput').value = '';
      if (document.getElementById('anchorIdInput')) document.getElementById('anchorIdInput').value = '';

      if (document.getElementById('filterSelect')) document.getElementById('filterSelect').value = 'none';
      if (document.getElementById('shutterSelect')) document.getElementById('shutterSelect').value = 'auto';

      document.querySelectorAll('.pill-btn').forEach(b => b.classList.remove('active'));
      
      showToast("Cleared! Build your own scene freely or pick from camera & ambient styles.");
      debounceCompile();
    }
    const clearToBuildYourOwn = clearToSurprise;

    function injectEnv(keyword) {
      const input = document.getElementById('environmentInput');
      const current = input.value.trim();
      const snippets = {
        'city street': 'bustling historic city street, weathered stone buildings, active sidewalk atmosphere',
        'luxury hotel': 'luxury hotel suite interior, warm linen drapes, soft ambient morning light',
        'coastal beach': 'windswept ocean beach, natural sand dunes, rolling gentle waves',
        'rural vineyard': 'rolling countryside vineyard, olive groves, warm late afternoon sun',
        'photo studio': 'clean commercial photography studio, white cyclorama wall, controlled strobe lighting',
        'architectural interior': 'monolithic concrete and timber architectural pavilion, high ceilings',
        'pine forest': 'misty pine forest mountain trail, deep green canopy, damp earth'
      };
      
      const addition = snippets[keyword] || keyword;
      input.value = current ? `${current}, ${addition}` : addition;
      debounceCompile();
    }

    function onTimeWeatherChange() {
      const val = document.getElementById('timeWeatherSelect').value;
      if (val === 'auto') {
        debounceCompile();
        return;
      }
      const labels = {
        golden_hour: "during warm golden hour sunset with long shadows and rim light",
        blue_hour: "at cool blue hour twilight with ambient city lights glowing",
        overcast: "under soft diffuse overcast skies with shadowless flattering light",
        noon_sun: "under bright direct midday sun with sharp contrast",
        rainy_wet: "during a gentle rain with wet reflective pavement and glistening surfaces",
        morning_fog: "in dense early morning fog with soft atmospheric light shafts",
        night_city: "at night illuminated by warm streetlamps and ambient city light"
      };
      const text = labels[val];
      const env = document.getElementById('environmentInput');
      if (text && !env.value.includes(text.split(" ")[1])) {
        env.value = env.value ? `${env.value}, ${text}` : text;
      }
      debounceCompile();
    }

    let lastInjectedCity = null;
    let lastInjectedVibe = null;

    const COUNTRY_CITY_DATA = {
      // United States (18 Cities)
      usa_nyc: "in New York City (Manhattan, SoHo cast-iron architecture, historic brownstones)",
      usa_la: "in Los Angeles (Venice, DTLA arts district, warm Southern California light)",
      usa_chicago: "in Chicago (Loop architectural canyons, riverwalk, classic brick brownstones)",
      usa_sf: "in San Francisco (Victorian Painted Ladies, steep cable car hill, Pacific bay fog)",
      usa_miami: "in Miami (South Beach pastel Art Deco, ocean palms, Biscayne Bay)",
      usa_seattle: "in Seattle (Pike Place market, Puget Sound waterfront, misty overcast)",
      usa_boston: "in Boston (Beacon Hill historic red brick, gas lamps, cobblestones)",
      usa_austin: "in Austin (South Congress avenue, vintage neon, warm Texas limestone)",
      usa_new_orleans: "in New Orleans (French Quarter ornate wrought-iron balconies, Creole cottages)",
      usa_las_vegas: "in Las Vegas (Strip neon marquee glare, mid-century retro, Mojave horizon)",
      usa_nashville: "in Nashville (Music Row historic brick recording studios, Broadway neon)",
      usa_philadelphia: "in Philadelphia (historic brick rowhomes, Rittenhouse cobblestones)",
      usa_dc: "in Washington D.C. (Neoclassical marble monuments, tree-lined Georgetown brick)",
      usa_denver: "in Denver (historic LoDo brick lofts, high-altitude Rocky Mountain backdrop)",
      usa_portland: "in Portland (Pearl District industrial brick, mossy evergreen mist)",
      usa_atlanta: "in Atlanta (Midtown lush tree canopy, historic Inman Park, modernist lofts)",
      usa_honolulu: "in Honolulu, Hawaii (Waikiki coastline, volcanic ridgelines, vibrant tropical light)",
      usa_santa_fe: "in Santa Fe, New Mexico (historic Pueblo adobe architecture, earth tones, high desert sun)",

      // Canada (11 Cities)
      can_toronto: "in Toronto (Victorian bay-and-gables, Financial District reflective glass)",
      can_vancouver: "in Vancouver (Gastown historic brick, coastal seawall, snow-capped mountain backdrop)",
      can_montreal: "in Montreal (Old Montreal cobblestones, historic greystone facades, Plateau exterior spiral stairs)",
      can_quebec_city: "in Quebec City (Château Frontenac, fortified Old Quebec stone walls, French colonial charm)",
      can_calgary: "in Calgary (contemporary high-rise skyline, Bow River, Rocky Mountain foothills)",
      can_ottawa: "in Ottawa (Gothic Revival Parliament stone towers, Rideau Canal, historic brick)",
      can_victoria: "in Victoria, British Columbia (Inner Harbour stone architecture, British colonial gardens, Pacific ocean air)",
      can_banff: "in Banff, Alberta (alpine timber lodges, glacial turquoise water, towering granite Rocky peaks)",
      can_halifax: "in Halifax, Nova Scotia (maritime harbor wharves, colorful weathered clapboard, historic stone citadel)",
      can_edmonton: "in Edmonton (river valley parkland, Old Strathcona historic red-brick facades)",
      can_winnipeg: "in Winnipeg (Exchange District terracotta masonry, Chicago-style historic architecture)",

      // Brazil (12 Cities)
      bra_rio: "in Rio de Janeiro (Copacabana curved mosaic promenade, Sugarloaf peak, lush Tijuca rainforest cliffs)",
      bra_saopaulo: "in São Paulo (Avenida Paulista modernist monoliths, Vila Madalena street art, dense concrete horizon)",
      bra_salvador: "in Salvador da Bahia (Pelourinho pastel colonial facades, baroque gilded churches, steep cobblestones)",
      bra_brasilia: "in Brasília (Oscar Niemeyer monumental white concrete curves, sweeping open sky, modernist esplanades)",
      bra_curitiba: "in Curitiba (botanical glass greenhouse dome, Araucaria pine avenues, clean modern urbanism)",
      bra_florianopolis: "in Florianópolis (Azorean fishing villages, emerald coastal lagoons, white sand dunes)",
      bra_belohorizonte: "in Belo Horizonte (Pampulha modernist curves, rolling iron-rich mountains, central market vitality)",
      bra_manaus: "in Manaus (historic Teatro Amazonas belle époque opera dome, Rio Negro riverfront, Amazon basin)",
      bra_recife: "in Recife (Recife Antigo Dutch colonial facades, mangrove waterways, Boa Viagem oceanfront)",
      bra_paraty: "in Paraty (UNESCO preserved whitewashed colonial walls, irregular stone cobblestones, coastal fjord backdrop)",
      bra_ouro_preto: "in Ouro Preto (dramatic baroque mountain hills, 18th-century stone churches, soapstone artistry)",
      bra_fortaleza: "in Fortaleza (Praia de Iracema oceanfront, traditional coastal jangadas, vibrant tropical sun)",

      // Europe (34 Cities)
      eur_paris: "in Paris (Haussmannian limestone facades, ornate wrought-iron balconies, zinc mansard rooftops)",
      eur_london: "in London (Georgian red brick, Portland stone, black iron railings, Thames river mist)",
      eur_milan: "in Milan (Duomo marble spires, Galleria glass vaults, quiet stone courtyards, Quadrilatero della Moda)",
      eur_rome: "in Rome (ancient Roman travertine, warm ochre palazzo facades, sunlit cobblestone piazzas)",
      eur_florence: "in Florence (Renaissance sandstone palazzi, terracotta rooftops, historic Arno river bridges)",
      eur_venice: "in Venice (Venetian Gothic canal palazzi, weathered Istrian stone, shimmering emerald reflections)",
      eur_berlin: "in Berlin (Bauhaus minimalism, industrial red-brick lofts, raw concrete, wide boulevards)",
      eur_amsterdam: "in Amsterdam (narrow gabled canal houses, red-brick bridges, serene waterway reflections)",
      eur_barcelona: "in Barcelona (Modernisme wrought-iron curves, warm Catalan stone, Mediterranean atmosphere)",
      eur_madrid: "in Madrid (Gran Vía neoclassical facades, historic Habsburg plazas, warm Castilian sunlight)",
      eur_lisbon: "in Lisbon (glazed ceramic azulejo tiles, terracotta rooftops, steep cobblestone miradouros)",
      eur_porto: "in Porto (Ribeira riverfront granite, blue azulejo cladding, Douro river gorge)",
      eur_vienna: "in Vienna (imperial Ringstraße facades, gilded Baroque palaces, grand marble coffeehouses)",
      eur_prague: "in Prague (Gothic spires, Charles Bridge stone statues, Bohemian cobblestone alleys)",
      eur_budapest: "in Budapest (Art Nouveau stone facades, thermal bath porticos, Danube river bridges)",
      eur_edinburgh: "in Edinburgh (Old Town dark volcanic stone closes, Georgian New Town sandstone elegance)",
      eur_dublin: "in Dublin (Georgian brick townhouses with colorful painted doors, Temple Bar cobblestones)",
      eur_copenhagen: "in Copenhagen (Nyhavn colorful timber-framed townhouses, minimalist Danish brick, canal wharves)",
      eur_stockholm: "in Stockholm (Gamla Stan ochre facades, Baltic waterways, clean Scandinavian granite)",
      eur_oslo: "in Oslo (fjord waterfront architecture, dark Nordic zinc, warm timber, clean northern light)",
      eur_helsinki: "in Helsinki (National Romantic rough granite, neoclassical Senate Square marble, Baltic breeze)",
      eur_reykjavik: "in Reykjavik (colorful corrugated iron townhouses, basalt stone harbor, crisp subarctic light)",
      eur_zurich: "in Zurich (Limmat river stone bridges, medieval Old Town guild houses, alpine views)",
      eur_geneva: "in Geneva (Lake Geneva promenade, Belle Époque grand hotels, distant Jura mountain ridge)",
      eur_munich: "in Munich (Bavarian neoclassical facades, Marienplatz Gothic arches, quiet courtyards)",
      eur_athens: "in Athens (ancient Acropolis marble colonnades, Plaka neoclassical pastel villas, Mediterranean sun)",
      eur_santorini: "in Santorini (cliffside whitewashed volcanic cave dwellings, cobalt blue domes, caldera drop)",
      eur_dubrovnik: "in Dubrovnik (polished limestone Stradun street, medieval fortress walls, deep Adriatic blue)",
      eur_warsaw: "in Warsaw (reconstructed royal Old Town pastel facades, sleek high-tech skyscrapers)",
      eur_brussels: "in Brussels (Grand Place ornate gilded guildhalls, Art Nouveau wrought iron)",
      eur_bruges: "in Bruges (medieval Flemish brick step-gables, quiet willow-lined canals, swan waters)",
      eur_monaco: "in Monaco (Riviera cliffside luxury villas, yacht harbor, marble casino esplanade)",
      eur_seville: "in Seville (Mudéjar tile courtyards, orange tree plazas, ornate wrought iron balconies)",
      eur_krakow: "in Krakow (Wawel royal castle stone, medieval Rynek Główny cloth hall, quiet cloisters)",

      // Asia (22 Cities)
      asia_tokyo: "in Tokyo (Shinjuku layered neon signage, Ginza architectural glass, quiet back-alley minimalism)",
      asia_kyoto: "in Kyoto (Gion preserved dark wood machiya, sliding shoji screens, moss-lined stone paths)",
      asia_osaka: "in Osaka (Dotonbori canal neon reflections, vibrant elevated flyovers, lively food alleyways)",
      asia_seoul: "in Seoul (Bukchon hanok curved tiled eaves set against futuristic Gangnam glass skyscrapers)",
      asia_busan: "in Busan (Gamcheon pastel hillside terraces, Haeundae coastal towers, sea breeze)",
      asia_singapore: "in Singapore (Marina Bay tropical biophilic high-rises, Peranakan painted shophouses)",
      asia_bangkok: "in Bangkok (Chao Phraya riverfront golden temple spires, bustling street stalls, modern skyways)",
      asia_chiang_mai: "in Chiang Mai (Lanna teakwood temples, ancient brick moat walls, mist-veiled mountain jungle)",
      asia_mumbai: "in Mumbai (Victorian Gothic stone arches, Marine Drive curved sea promenade, heritage charm)",
      asia_delhi: "in New Delhi (red sandstone Mughal arches, sprawling tree-lined imperial avenues, Lodhi gardens)",
      asia_hong_kong: "in Hong Kong (dense vertical skyscraper canyons, glowing street signs, Victoria Harbour ferries)",
      asia_taipei: "in Taipei (Ximending neon alleys, misty mountain horizons, weathered Japanese-era red brick)",
      asia_shanghai: "in Shanghai (The Bund 1920s neoclassical stone facades facing futuristic Pudong towers)",
      asia_beijing: "in Beijing (historic hutong grey-brick courtyards, Forbidden City vermilion walls, modern steel arches)",
      asia_saigon: "in Ho Chi Minh City (French colonial yellow stucco, bustling tree-lined boulevards, lush banyans)",
      asia_hanoi: "in Hanoi (Old Quarter narrow tube houses, French colonial shutters, misty Hoan Kiem lake)",
      asia_kuala_lumpur: "in Kuala Lumpur (Petronas stainless steel minarets, lush tropical greenery, Moorish arches)",
      asia_jakarta: "in Jakarta (Kota Tua Dutch colonial heritage, gleaming high-rise glass corridors)",
      asia_bali: "in Bali (Ubud) (carved volcanic stone temple split gates, emerald terraced rice paddies, frangipani blossoms)",
      asia_manila: "in Manila (Intramuros fortified stone walls, Spanish cobblestones, Manila Bay sunset)",
      asia_colombo: "in Colombo (Geoffrey Bawa tropical modernism, cinnamon gardens, Indian Ocean sea breeze)",
      asia_kathmandu: "in Kathmandu (carved Newar wooden lattice windows, ancient brick pagodas, crisp Himalayan air)",

      // Oceania (12 Cities)
      oce_sydney: "in Sydney (Harbour Opera House white sails, sandstone heritage rocks, bright Pacific coastal light)",
      oce_melbourne: "in Melbourne (bluestone laneways, Victorian cast-iron verandahs, specialty coffee arcades)",
      oce_brisbane: "in Brisbane (Queenslander timber stilt houses, subtropical river bends, modern sandstone)",
      oce_perth: "in Perth (Swan River waterfront, limestone heritage facades, brilliant Western Australian sunlight)",
      oce_adelaide: "in Adelaide (historic stone cottage terraces, expansive parkland rings, sandstone churches)",
      oce_hobart: "in Hobart (Salamanca sandstone Georgian warehouses, Mount Wellington backdrop, cold southern harbor)",
      oce_gold_coast: "in Gold Coast (gleaming oceanfront high-rises, golden sand surf breaks, subtropical glare)",
      oce_auckland: "in Auckland (volcanic harbour cones, coastal yacht marinas, contemporary waterfront glass)",
      oce_wellington: "in Wellington (timber hillside cottages, steep cable car slopes, windy Cook Strait light)",
      oce_queenstown: "in Queenstown (alpine schist stone lodges, Lake Wakatipu turquoise waters, Remarkables jagged peaks)",
      oce_christchurch: "in Christchurch (Avon river weeping willows, contemporary low-rise architecture, lush English gardens)",
      oce_suva: "in Suva, Fiji (South Pacific colonial timber verandas, lush rainforest backdrop, coral sea breeze)",

      // The Orient (Middle East, Levant, Silk Road, North Africa - 22 Cities)
      ori_istanbul: "in Istanbul (Bosphorus strait waters, Byzantine domes, Ottoman stone minarets, historic wooden yalıs)",
      ori_dubai: "in Dubai (futuristic Burj glass spires, DIFC polished marble plazas, golden desert highway horizons)",
      ori_abu_dhabi: "in Abu Dhabi (Sheikh Zayed white marble colonnades, Louvre geometric dome shade, Persian Gulf azure)",
      ori_doha: "in Doha (Museum of Islamic Art geometric limestone, Souq Waqif textured mud-rendered walls)",
      ori_muscat: "in Muscat (low-rise whitewashed coastal architecture, crenellated desert forts, craggy Hajar mountains)",
      ori_riyadh: "in Riyadh (Al Masmak clay fortress, KAFD geometric glass towers, Najdi architectural motifs)",
      ori_alula: "in AlUla (Hegra monumental carved sandstone tombs, mirrored desert architecture, golden canyon dusk)",
      ori_cairo: "in Cairo (historic Islamic Cairo minarets, alabaster courtyards, golden Nile atmospheric dust haze)",
      ori_alexandria: "in Alexandria (Corniche Mediterranean sea promenade, Greco-Roman heritage, vintage Art Deco cafes)",
      ori_luxor: "in Luxor (monumental Karnak sandstone hypostyle columns, hieroglyphic reliefs, West Bank desert cliffs)",
      ori_marrakech: "in Marrakech (ochre tadelakt clay walls, riad courtyard fountains, intricate zellij tilework, warm lantern glow)",
      ori_casablanca: "in Casablanca (Hassan II coastal oceanfront mosque, white Mauresque Art Deco buildings)",
      ori_fes: "in Fes (medieval walled Medina labyrinth, Chouara tanneries clay vats, carved cedar wood madrasas)",
      ori_beirut: "in Beirut (Levantine triple-arched sandstone villas, French Mandate wrought iron, Mediterranean corniche)",
      ori_amman: "in Amman (terraced beige limestone hillside cubes, ancient Roman theater, desert twilight)",
      ori_petra: "in Petra (rosy sandstone Siq gorge, rock-cut Treasury facade, ancient Nabataean stone architecture)",
      ori_jerusalem: "in Jerusalem (golden Jerusalem limestone walls, ancient arched stone passageways, olive groves)",
      ori_samarkand: "in Samarkand (Registan square majestic azure-glazed tiles, ribbed turquoise domes, Silk Road majesty)",
      ori_bukhara: "in Bukhara (ancient Kalyan minaret baked brickwork, desert trading domes, historic mudbrick walls)",
      ori_isfahan: "in Isfahan (Naqsh-e Jahan turquoise mosaic tiles, Sheikh Lotfollah vaulted ceilings, Si-o-se-pol stone arches)",
      ori_baku: "in Baku (medieval Shirvanshah limestone fortress paired with futuristic Flame Towers glass curves)",
      ori_tbilisi: "in Tbilisi (cliffside carved wooden lace balconies, Narikala fortress, sulfur bath brick domes)"
    };

    const GEOGRAPHIC_VIBE_DATA = {
      // Historic & Classical Architecture
      haussmann: "Haussmannian limestone facade, ornate wrought-iron balconies, zinc mansard rooftops, classic grand boulevard scale",
      cast_iron_soho: "historic cast-iron architectural facade, exterior fire escapes, Belgian block cobblestones, high warehouse windows",
      georgian_brick: "refined Georgian red brickwork, classic black iron railings, white sash windows, muted diffuse overcast light",
      classical_marble: "classical marble porticos, fluted colonnades, carved pediments, deep geometric shadow relief",
      medieval_fortress: "ancient fortress stone, medieval cobblestone alleys, heavy timber lintels, weathered masonry patinas",
      baroque_colonial: "weathered pastel stucco, sculpted baroque curves, decorative glazed azulejos, sun-drenched stone plazas",
      gothic_stone: "weathered Gothic sandstone spires, pointed arches, flying buttresses, leaded windows, deep cathedral shadows",

      // Modern, Industrial & Urban Atmosphere
      modern_skyscrapers: "modernist glass curtain skyscrapers, cantilevered brushed steel beams, sharp reflective geometric angles",
      industrial_brick: "industrial red-brick warehouse facade, black steel window mullions, exposed rivets, weathered industrial patina",
      brutalist_concrete: "monumental board-formed raw concrete, sculptural angular monoliths, deep recessed clerestory shadows",
      art_deco_brass: "Art Deco geometric terrazzo floors, fluted pilasters, warm polished brass filigree, streamlined stepped facades",
      megacity_flyovers: "sprawling multi-level urban flyovers, kinetic traffic light streaks, elevated concrete piers, distant city glow",
      narrow_neon_alleys: "narrow rain-slicked back-alley, glowing suspended neon signage, reflective wet puddle highlights, atmospheric steam",
      urban_noir_sodium: "steamy night asphalt, high-contrast warm sodium-vapor and tungsten streetlights, deep dramatic noir shadows",

      // Regional, Coastal & Environmental Archetypes
      mediterranean_whitewash: "sun-bleached whitewashed stucco walls, terracotta roof tiles, vibrant bougainvillea, deep azure Mediterranean sea horizon",
      tuscan_terracotta: "terracotta stone terraces, towering cypress tree avenues, rustic olive groves, warm late-afternoon golden dust",
      traditional_timber_lattice: "traditional cedar timber lattice screens, sliding shoji partitions, tatami textures, hanging paper lanterns",
      desert_sandstone_oasis: "carved desert sandstone rock faces, earthen adobe walls, palm frond shade, geometric slit light rays",
      tropical_oceanfront: "coastal palm fronds, humid sea spray mist, sun-bleached driftwood, high-contrast midday tropical sunlight",
      maritime_harbor: "active working maritime harbor, weathered wooden pier pilings, heavy mooring ropes, salty ocean fog",
      alpine_chalet: "high-altitude alpine schist stone, weathered heavy timber log beams, steep eaves, crisp snow-reflected mountain light",
      nordic_minimalist: "Nordic granite stone slabs, pale Douglas fir timber, mossy evergreen fringes, crisp diffuse northern daylight",
      subtropical_courtyard: "verdant enclosed courtyard, tiered carved stone water fountain, terracotta planters, cascading tropical foliage",
      river_embankment: "fog-veiled river embankment, arched granite stone viaducts, vintage gaslamp glow, quiet water surface",
      oriental_geometric_mosaic: "intricate Islamic geometric zellij mosaic tiles, carved horseshoe archways, pierced brass lantern patterns, fountain courtyard"
    };

    function onCountryCityChange() {
      const select = document.getElementById('countryCitySelect');
      const val = select ? select.value : 'none';
      const env = document.getElementById('environmentInput');

      if (lastInjectedCity && env.value.includes(lastInjectedCity)) {
        env.value = env.value.replace(lastInjectedCity, '').replace(/^,\\s*|,\\s*$/g, '').replace(/,\\s*,/g, ',').trim();
      }

      if (val !== 'none' && COUNTRY_CITY_DATA[val]) {
        const text = COUNTRY_CITY_DATA[val];
        lastInjectedCity = text;
        if (!env.value.includes(text)) {
          env.value = env.value ? `${env.value}, ${text}` : text;
        }
      } else {
        lastInjectedCity = null;
      }

      // Sync backward compatibility shim
      const legacySelect = document.getElementById('cityVibeSelect');
      if (legacySelect) {
        if (val.includes('paris')) legacySelect.value = 'paris';
        else if (val.includes('tokyo')) legacySelect.value = 'tokyo';
        else if (val.includes('nyc')) legacySelect.value = 'nyc';
        else if (val.includes('london')) legacySelect.value = 'london';
        else if (val.includes('milan')) legacySelect.value = 'milan';
        else legacySelect.value = 'none';
      }

      debounceCompile();
    }

    function onGeographicVibeChange() {
      const select = document.getElementById('geographicVibeSelect');
      const val = select ? select.value : 'none';
      const env = document.getElementById('environmentInput');

      if (lastInjectedVibe && env.value.includes(lastInjectedVibe)) {
        env.value = env.value.replace(lastInjectedVibe, '').replace(/^,\\s*|,\\s*$/g, '').replace(/,\\s*,/g, ',').trim();
      }

      if (val !== 'none' && GEOGRAPHIC_VIBE_DATA[val]) {
        const text = GEOGRAPHIC_VIBE_DATA[val];
        lastInjectedVibe = text;
        if (!env.value.includes(text)) {
          env.value = env.value ? `${env.value}, ${text}` : text;
        }
      } else {
        lastInjectedVibe = null;
      }

      debounceCompile();
    }

    function onCityVibeChange() {
      const val = document.getElementById('cityVibeSelect') ? document.getElementById('cityVibeSelect').value : 'none';
      syncLegacyCityVibe(val);
      onCountryCityChange();
      onGeographicVibeChange();
    }

    function onProfileChange() {
      const select = document.getElementById('profileSelect');
      const profileId = select.value;
      const selected = availableProfiles.find(p => p.id === profileId);

      if (selected) {
        document.getElementById('sensorGateMeta').textContent = selected.sensor || selected.title;
      }

      // Populate lenses
      const lensSelect = document.getElementById('lensSelect');
      lensSelect.innerHTML = '';
      const catalog = LENS_CATALOG[profileId] || [];
      catalog.forEach(l => {
        const opt = document.createElement('option');
        opt.value = l.split(" (")[0];
        opt.textContent = l;
        lensSelect.appendChild(opt);
      });

      document.getElementById('customLensInput').value = '';

      const camPresetEl = document.getElementById('cameraPresetSelect');
      if (selected && selected.aperture && (!camPresetEl || camPresetEl.value === 'none')) {
        setAperture(selected.aperture);
      } else {
        debounceCompile();
      }
    }

    function onLensSelectChange() {
      document.getElementById('customLensInput').value = '';
      debounceCompile();
    }

    function setFraming(val) {
      document.getElementById('framingInput').value = val;
      document.querySelectorAll('.pill-btn').forEach(btn => {
        btn.classList.toggle('active', btn.getAttribute('onclick').includes(val));
      });
      debounceCompile();
    }

    function setAperture(val) {
      activeAperture = val;
      document.querySelectorAll('.dial-btn').forEach(btn => {
        btn.classList.toggle('active', btn.textContent.trim() === val);
      });
      document.getElementById('apertureMeta').textContent = `${val} Target`;

      const dofEl = document.getElementById('dofHint');
      if (['f/1.2', 'f/1.4', 'f/2.0'].includes(val)) {
        dofEl.textContent = "Razor-thin planar isolation, dreamy spherical background blur";
      } else if (['f/2.8', 'f/4.0'].includes(val)) {
        dofEl.textContent = "Smooth editorial falloff, tack-sharp subject with creamy depth";
      } else if (['f/5.6', 'f/8.0'].includes(val)) {
        dofEl.textContent = "Maximum optical MTF acutance & edge-to-edge sensor contrast";
      } else {
        dofEl.textContent = "Deep architectural depth of field, corner-to-corner clarity";
      }

      debounceCompile();
    }

    function setTarget(engine) {
      activeTarget = engine;
      document.querySelectorAll('.tab').forEach(t => {
        t.classList.toggle('active', t.getAttribute('onclick').includes(engine));
      });
      const badgeMap = {
        gpt_images: "GPT IMAGES // MASTER EXECUTION PROMPT",
        imagen: "GEMINI IMAGES // IMAGEN 3 PROSE",
        qwen_image: "QWEN-IMAGE-2.1-TURBO (8-STEP Q8_0) // 7B DIT + QWEN3-VL-8B LOCAL METAL",
        firefly: "ADOBE FIREFLY // IMAGE 5 / IMAGE 4 ULTRA PHOTOGRAPHY",
        flux_raw: "FLUX1.1 [PRO] ULTRA RAW // RAW=TRUE SENSOR FIDELITY",
        runway: "RUNWAY GEN-4 IMAGE // CINEMATIC PRODUCTION STILL",
        humain: "HUMAIN IMAGE 1 // FORENSIC BIOMETRIC PORTRAIT",
        midjourney: "MIDJOURNEY v8.2 // RAW SPEC",
        flux: "FLUX.1 // DIRECT PHYSICAL SPEC",
        sdxl: "SDXL DUAL // POSITIVE + NEGATIVE CHANNELS",
        raw: "RAW HARDWARE AUDIT // FORMATTED SPEC",
        json: "JSON ALL-IN-ONE PROMPT // STRUCTURED PAYLOAD",
      };
      document.getElementById('targetBadge').textContent = badgeMap[engine] || engine.toUpperCase();
      return compile();
    }

    function onScenarioPromptInput(val) {
      const subjectEl = document.getElementById('subjectInput');
      if (subjectEl) subjectEl.value = val;
      debounceCompile();
    }

    function onSubjectInput(val) {
      const scenarioEl = document.getElementById('scenarioPromptInput');
      if (scenarioEl) scenarioEl.value = val;
      debounceCompile();
    }

    function onScenarioPromptEnter() {
      const scenarioEl = document.getElementById('scenarioPromptInput');
      const val = scenarioEl ? scenarioEl.value : '';
      const subjectEl = document.getElementById('subjectInput');
      if (subjectEl) subjectEl.value = val;
      compile();
      if (typeof runRigAdvisor === 'function') {
        runRigAdvisor();
      }
    }

    function onScenarioPromptCompile() {
      const scenarioEl = document.getElementById('scenarioPromptInput');
      const val = scenarioEl ? scenarioEl.value : '';
      const subjectEl = document.getElementById('subjectInput');
      if (subjectEl) subjectEl.value = val;
      compile();
    }

    function debounceCompile() {
      clearTimeout(compileTimer);
      compileTimer = setTimeout(compile, 150);
    }

    async function compile() {
      const customLens = document.getElementById('customLensInput').value.trim();
      const selectedLens = customLens || document.getElementById('lensSelect').value;

      const lightingMap = {
        strobe_para: "Studio Strobe: 35-45° Directional Key with Black Foam-Core Negative Fill, single-axis specular catchlight (1/1600s leaf sync)",
        window_daylight: "Directional Daylight with Soft Diffusion, Organic Natural Falloff",
        beauty_dish: "High-Fashion Beauty Dish with 20° Honeycomb Grid & Diffuser Sock, sculpted shadow cheekbones",
        rembrandt_key: "Dramatic Chiaroscuro / Rembrandt Single-Source Key with Deep Negative Fill (4:1 Contrast Ratio)",
        golden_hour: "Low-Angle Golden Hour Sunlight with Unbleached Muslin Bounce, warm rim flare",
        hard_flash: "Direct Hard On-Camera Strobe with High-Contrast Falloff, sharp 90s editorial shadows",
        tungsten_candle: "Practical Low-Light Tungsten & Candlelight, warm intimate illumination",
        architectural_skylight: "Diffused Architectural Clerestory Daylight with Immaculate Tonal Roll-off"
      };

      const filmMap = {
        digital_raw: "16-bit Uncompressed Digital Raw Capture (Neutral Dynamic Range)",
        portra_400: "Kodak Professional Portra 400 (Warm Natural Skin Tones, Fine Dye Clouds)",
        portra_160: "Kodak Professional Portra 160 (Ultra-Fine Grain, Pastel Highlights)",
        tri_x_400: "Kodak Tri-X 400 (Classic Silver Halide High-Contrast Monochrome)",
        ilford_hp5: "Ilford HP5 Plus (Gentle Medium-Contrast Silver Monochrome)",
        provia_100f: "Fujifilm Provia 100F (Professional Reversal Slide Film)",
        classic_chrome: "Fujifilm Classic Chrome (Documentary Muted Saturation, Hard Contrast)",
        cinestill_800t: "Cinestill 800T (Tungsten Cinema Stock with Red Specular Halation)",
        arri_logc4: "ARRI LogC4 / Kodak 2383 Feature Film Print LUT Profile"
      };

      const filterMap = {
        none: "",
        pro_mist_eighth: "Tiffen Black Pro-Mist 1/8 (Gentle Highlight Bloom without loss of pore definition)",
        pro_mist_quarter: "Tiffen Black Pro-Mist 1/4 (Creamy Highlight Glow & Flare)",
        hollywood_black: "Schneider Hollywood Black Magic (Dermal Micro-Softening with Preserved Acutance)",
        cpl: "Circular Polarizer (CPL Glare Suppression on Skin and Reflective Surfaces)",
        anamorphic_streak: "Anamorphic 2x Cylindrical (Horizontal Flare & Oval Out-of-Focus Elements)"
      };

      const shutterMap = {
        sync_1600: "1/1600s Leaf Shutter High-Speed Sync Freeze",
        sync_400: "1/400s High-Speed Sync (Sony a1 II Stacked Freeze)",
        sync_500: "1/500s Strobe Synchronized Action Freeze",
        shutter_125: "1/125s Natural Handheld Exposure",
        shutter_180: "180° Cinema Shutter Angle (1/48s Organic Motion Cadence)",
        shutter_drag: "1/15s Shutter Drag with Rear-Curtain Flash Trace"
      };

      let refPayload = null;
      if (refData && refData.active) {
        const preserved = [];
        if (document.getElementById('chkFacial').checked) preserved.push("facial geometry and bone structure");
        if (document.getElementById('chkGaze').checked) preserved.push("eye shape and gaze direction");
        if (document.getElementById('chkProportions').checked) preserved.push("anatomical proportions");
        if (document.getElementById('chkLighting').checked) preserved.push("lighting falloff and mood");

        const fidelityVal = parseInt(document.getElementById('fidelitySlider').value, 10) / 100;
        const denoiseVal = (activeRefMode === 'restore' || activeRefMode === 'depixelate') ? 0.25 : (activeRefMode === 'outpaint' ? 0.40 : 0.65);

        let refModeStr = "restore_upscale";
        if (activeRefMode === 'sequential_recon') refModeStr = "sequential_recon_4x";
        if (activeRefMode === 'depixelate') refModeStr = "depixelate_gfx100rf";
        if (activeRefMode === 'transform') refModeStr = "transform_adapt";
        if (activeRefMode === 'outpaint') refModeStr = "outpaint_full_body";
        if (activeRefMode === 'product') refModeStr = "product_lock";

        refPayload = {
          filename: refData.filename,
          mode: refModeStr,
          fidelity_lock: fidelityVal,
          denoise_strength: denoiseVal,
          detected_aspect_ratio: refData.aspect_ratio,
          preserved_elements: preserved,
        };
      } else if (activeRefMode === 'product') {
        const cropVal = document.getElementById('productCropInput') ? document.getElementById('productCropInput').value.trim() : "";
        refPayload = {
          filename: cropVal || "product_reference_crop.png",
          mode: "product_lock",
          fidelity_lock: 0.95,
          denoise_strength: 0.20,
          detected_aspect_ratio: "4:5",
          preserved_elements: [
            "cap closure geometry",
            "label kerning and typography",
            "manufacturing parting seams",
            "material surface finish",
            "exact SKU color"
          ]
        };
      }

      const aspectEl = document.getElementById('aspectSelect');
      const selectedResText = aspectEl && aspectEl.selectedOptions && aspectEl.selectedOptions[0] ? aspectEl.selectedOptions[0].text : null;

      const payload = {
        scene: document.getElementById('subjectInput').value || 'Subject',
        target: activeTarget,
        profile: document.getElementById('profileSelect').value || 'sony_a1_ii',
        framing: document.getElementById('framingInput').value,
        environment: document.getElementById('environmentInput').value,
        wardrobe: document.getElementById('wardrobeInput').value,
        mood: document.getElementById('moodInput').value,
        aperture: activeAperture,
        lens: selectedLens,
        aspect_ratio: document.getElementById('aspectSelect').value,
        lighting: lightingMap[document.getElementById('lightingSelect').value],
        film_stock: filmMap[document.getElementById('filmStockSelect').value],
        optical_filter: filterMap[document.getElementById('filterSelect').value],
        shutter_speed: shutterMap[document.getElementById('shutterSelect').value],
        reference: refPayload,
        product_crop: document.getElementById('productCropInput') ? document.getElementById('productCropInput').value : null,
        sku_color: document.getElementById('skuColorInput') ? document.getElementById('skuColorInput').value : null,
        cap_geometry: document.getElementById('capGeometryInput') ? document.getElementById('capGeometryInput').value : null,
        label_kerning: document.getElementById('labelKerningInput') ? document.getElementById('labelKerningInput').value : null,
        material_finish: document.getElementById('materialFinishInput') ? document.getElementById('materialFinishInput').value : null,
        seam_geometry: document.getElementById('seamsInput') ? document.getElementById('seamsInput').value : null,
        approval_gate_100pct: document.getElementById('chkApprovalGate') ? document.getElementById('chkApprovalGate').checked : true,
        sharpness_protocol: document.getElementById('chkSharpness') ? document.getElementById('chkSharpness').checked : true,
        suppress_text_branding: document.getElementById('chkAntiBrand') ? document.getElementById('chkAntiBrand').checked : true,
        human_skin_realism: document.getElementById('chkSkinRealism') ? document.getElementById('chkSkinRealism').checked : true,
        content_type: document.getElementById('contentTypeSelect') ? document.getElementById('contentTypeSelect').value : 'photograph',
        text_preservation: document.getElementById('chkTextPreserve') ? document.getElementById('chkTextPreserve').checked : true,
        output_resolution: selectedResText,
        hand_lock: document.getElementById('chkHandLock') ? document.getElementById('chkHandLock').checked : false,
        grip_type: (document.getElementById('gripTypeSelect') && document.getElementById('gripTypeSelect').value !== 'default') ? document.getElementById('gripTypeSelect').value : null,
        hand_details: document.getElementById('handDetailsInput') ? document.getElementById('handDetailsInput').value.trim() : null,
        anamorphic: document.getElementById('chkAnamorphic') ? document.getElementById('chkAnamorphic').checked : false,
        squeeze: (document.getElementById('squeezeSelect') && document.getElementById('squeezeSelect').value !== 'default') ? document.getElementById('squeezeSelect').value : null,
        streak_flare: (document.getElementById('streakFlareSelect') && document.getElementById('streakFlareSelect').value !== 'none') ? document.getElementById('streakFlareSelect').value : null,
        iris_blades: (document.getElementById('irisBladesSelect') && document.getElementById('irisBladesSelect').value !== 'default') ? document.getElementById('irisBladesSelect').value : null,
        gobo: (document.getElementById('goboSelect') && document.getElementById('goboSelect').value !== 'none') ? document.getElementById('goboSelect').value : null,
        grip_modifier: (document.getElementById('gripModifierSelect') && document.getElementById('gripModifierSelect').value !== 'none') ? document.getElementById('gripModifierSelect').value : null,
        lighting_ratio: (document.getElementById('lightingRatioSelect') && document.getElementById('lightingRatioSelect').value !== 'default') ? document.getElementById('lightingRatioSelect').value : null,
        copy_space: (document.getElementById('copySpaceSelect') && document.getElementById('copySpaceSelect').value !== 'none') ? document.getElementById('copySpaceSelect').value : null,
        ad_safe_zone: (document.getElementById('adSafeZoneSelect') && document.getElementById('adSafeZoneSelect').value !== 'none') ? document.getElementById('adSafeZoneSelect').value : null,
        body_volume: document.getElementById('bodyVolumeInput') ? document.getElementById('bodyVolumeInput').value.trim() : null,
        weight_lb: document.getElementById('weightLbInput') ? (parseInt(document.getElementById('weightLbInput').value, 10) || null) : null,
        material: (document.getElementById('materialStyleSelect') && document.getElementById('materialStyleSelect').value !== 'none') ? document.getElementById('materialStyleSelect').value : null,
        background_style: (document.getElementById('bgStyleSelect') && document.getElementById('bgStyleSelect').value !== 'default') ? document.getElementById('bgStyleSelect').value : null,
        volumetric_4d: document.getElementById('chkVolumetric4D') ? document.getElementById('chkVolumetric4D').checked : false,
        remove_text: document.getElementById('chkRemoveText') ? document.getElementById('chkRemoveText').checked : false,
        paper: (document.getElementById('paperProfileSelect') && document.getElementById('paperProfileSelect').value !== 'none') ? document.getElementById('paperProfileSelect').value : null,
        policy_safe: document.getElementById('chkPolicySafe') ? document.getElementById('chkPolicySafe').checked : false,
        probe: (document.getElementById('probeSelect') && document.getElementById('probeSelect').value !== 'none') ? document.getElementById('probeSelect').value : null,
        min_mb: document.getElementById('minMbInput') ? (parseFloat(document.getElementById('minMbInput').value) || null) : null,
        cct: document.getElementById('cctInput') ? (parseInt(document.getElementById('cctInput').value, 10) || null) : null,
        lux: document.getElementById('luxInput') ? (parseInt(document.getElementById('luxInput').value, 10) || null) : null,
        cri: document.getElementById('criInput') ? (parseFloat(document.getElementById('criInput').value) || null) : null,
        wall_surround: document.getElementById('wallSurroundInput') ? document.getElementById('wallSurroundInput').value.trim() : null,
        gallery_zone: document.getElementById('galleryZoneInput') ? document.getElementById('galleryZoneInput').value.trim() : null,
        anchor_id: document.getElementById('anchorIdInput') ? document.getElementById('anchorIdInput').value.trim() : null,
        skin_lighting: (document.getElementById('skinLightingSelect') && document.getElementById('skinLightingSelect').value !== 'none') ? document.getElementById('skinLightingSelect').value : null,
        sequential_recon_orchestrator: (activeRefMode === 'sequential_recon'),
        processing_path: (document.getElementById('processingPathSelect') ? document.getElementById('processingPathSelect').value : 'path_b'),
        lean_mode: document.getElementById('chkLeanMode') ? document.getElementById('chkLeanMode').checked : false,
      };

      try {
        const res = await fetch('/api/compile', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });

        if (!res.ok) throw new Error(await res.text());

        const data = await res.json();
        renderOutput(data);
      } catch (err) {
        console.error("Compilation error:", err);
        document.getElementById('positiveOutput').textContent = "Error compiling prompt: " + err.message;
      }
    }

    let currentPayload = null;

    function renderOutput(data) {
      currentPayload = data;
      // Display the unified prompt (positive payload + anti-artifact negative shield) in the primary output
      const displayedText = data.unified_prompt || data.positive_prompt || '';
      document.getElementById('positiveOutput').textContent = displayedText;
      document.getElementById('negativeOutput').textContent = data.negative_prompt || 'None required for this engine (negative constraints are baked into the positive prompt flags).';

      const sizeBadge = document.getElementById('promptSizeBadge');
      if (sizeBadge) {
        const trimmed = displayedText.trim();
        const wordCount = trimmed ? trimmed.split(/\\s+/).length : 0;
        const charCount = trimmed.length;
        const isLean = Boolean(data.parameters && data.parameters.lean_mode);
        sizeBadge.textContent = `${isLean ? '⚡ ' : ''}${wordCount}w • ${charCount.toLocaleString()} chars`;
        sizeBadge.style.color = isLean ? '#fcd34d' : 'var(--text-secondary)';
        sizeBadge.style.borderColor = isLean ? 'rgba(245, 158, 11, 0.4)' : 'rgba(148, 163, 184, 0.25)';
      }

      // Live 1,024-character limit telemetry badge for Adobe Firefly
      const fireflyBadge = document.getElementById('fireflyCharBadge');
      if (fireflyBadge) {
        if (activeTarget === 'firefly') {
          const charCount = (data.positive_prompt || '').length;
          const isSafe = charCount <= 1024;
          fireflyBadge.style.display = 'inline-block';
          fireflyBadge.style.color = isSafe ? 'var(--accent-green)' : '#f87171';
          fireflyBadge.style.background = isSafe ? 'rgba(16, 185, 129, 0.12)' : 'rgba(239, 68, 68, 0.15)';
          fireflyBadge.style.borderColor = isSafe ? 'rgba(16, 185, 129, 0.3)' : 'rgba(239, 68, 68, 0.3)';
          fireflyBadge.textContent = `${isSafe ? '✓' : '⚠️'} ${charCount} / 1,024 CHARS`;
        } else {
          fireflyBadge.style.display = 'none';
        }
      }

      // Render 100% Commercial SKU Approval Gate Live Telemetry if product lock is active
      const gateCard = document.getElementById('approvalGateCard');
      const isProductActive = (activeRefMode === 'product') ||
                              (data.metadata && data.metadata.reference_mode === 'product_lock') ||
                              (data.parameters && data.parameters.approval_gate_100pct === true) ||
                              (document.getElementById('productCropInput') && document.getElementById('productCropInput').value.trim() !== '') ||
                              (document.getElementById('capGeometryInput') && document.getElementById('capGeometryInput').value.trim() !== '');

      if (gateCard) {
        if (isProductActive) {
          gateCard.style.display = 'block';
          const container = document.getElementById('gateChecklistContainer');
          const capVal = (document.getElementById('capGeometryInput') && document.getElementById('capGeometryInput').value.trim()) || 'Preserved from crop / anti-dropper';
          const kernVal = (document.getElementById('labelKerningInput') && document.getElementById('labelKerningInput').value.trim()) || 'Zero hallucinated text / locked tracking';
          const seamVal = (document.getElementById('seamsInput') && document.getElementById('seamsInput').value.trim()) || 'Mold lines & rim structure verified';
          const matVal = (document.getElementById('materialFinishInput') && document.getElementById('materialFinishInput').value.trim()) || 'Refractive index & specular verified';
          const skuVal = (document.getElementById('skuColorInput') && document.getElementById('skuColorInput').value.trim()) || 'Pantone / hex lock verified';

          container.innerHTML = `
            <div style="background: rgba(16, 185, 129, 0.08); border: 1px solid rgba(16, 185, 129, 0.25); border-radius: 6px; padding: 0.5rem;">
              <div style="font-size: 0.72rem; font-weight: 700; color: var(--accent-green);">✓ Gate 1: Cap Geometry</div>
              <div style="font-size: 0.65rem; color: var(--text-secondary); margin-top: 2px;">${capVal}</div>
            </div>
            <div style="background: rgba(16, 185, 129, 0.08); border: 1px solid rgba(16, 185, 129, 0.25); border-radius: 6px; padding: 0.5rem;">
              <div style="font-size: 0.72rem; font-weight: 700; color: var(--accent-green);">✓ Gate 2: Label Kerning</div>
              <div style="font-size: 0.65rem; color: var(--text-secondary); margin-top: 2px;">${kernVal}</div>
            </div>
            <div style="background: rgba(16, 185, 129, 0.08); border: 1px solid rgba(16, 185, 129, 0.25); border-radius: 6px; padding: 0.5rem;">
              <div style="font-size: 0.72rem; font-weight: 700; color: var(--accent-green);">✓ Gate 3: Seams & Rims</div>
              <div style="font-size: 0.65rem; color: var(--text-secondary); margin-top: 2px;">${seamVal}</div>
            </div>
            <div style="background: rgba(16, 185, 129, 0.08); border: 1px solid rgba(16, 185, 129, 0.25); border-radius: 6px; padding: 0.5rem;">
              <div style="font-size: 0.72rem; font-weight: 700; color: var(--accent-green);">✓ Gate 4: Material Finish</div>
              <div style="font-size: 0.65rem; color: var(--text-secondary); margin-top: 2px;">${matVal}</div>
            </div>
            <div style="background: rgba(16, 185, 129, 0.08); border: 1px solid rgba(16, 185, 129, 0.25); border-radius: 6px; padding: 0.5rem;">
              <div style="font-size: 0.72rem; font-weight: 700; color: var(--accent-green);">✓ Gate 5: SKU Color</div>
              <div style="font-size: 0.65rem; color: var(--text-secondary); margin-top: 2px;">${skuVal}</div>
            </div>
          `;
        } else {
          gateCard.style.display = 'none';
        }
      }

      // Render Biomechanical Hand Precision Gate Live Telemetry
      const handCard = document.getElementById('handGateCard');
      const isHandActive = (document.getElementById('chkHandLock') && document.getElementById('chkHandLock').checked) ||
                           (data.parameters && data.parameters.hand_biomechanics_gate === true) ||
                           (data.metadata && data.metadata.hand_lock === true);
      if (handCard) {
        if (isHandActive) {
          handCard.style.display = 'block';
          const container = document.getElementById('handChecklistContainer');
          const gripVal = (document.getElementById('gripTypeSelect') && document.getElementById('gripTypeSelect').value !== 'default') ? document.getElementById('gripTypeSelect').value.replace(/_/g, ' ').toUpperCase() : 'PRECISION PINCH / WRAP';
          const detailsVal = (document.getElementById('handDetailsInput') && document.getElementById('handDetailsInput').value.trim()) || '5-ray metacarpal architecture (2:3:4:3.5:2.5 length ratio)';

          container.innerHTML = `
            <div style="background: rgba(6, 182, 212, 0.08); border: 1px solid rgba(6, 182, 212, 0.25); border-radius: 6px; padding: 0.5rem;">
              <div style="font-size: 0.72rem; font-weight: 700; color: var(--accent-cyan);">✓ Gate H1: Metacarpal Ray Ratio</div>
              <div style="font-size: 0.65rem; color: var(--text-secondary); margin-top: 2px;">2:3:4:3.5:2.5 Ray Structure Locked (5 distinct rays)</div>
            </div>
            <div style="background: rgba(6, 182, 212, 0.08); border: 1px solid rgba(6, 182, 212, 0.25); border-radius: 6px; padding: 0.5rem;">
              <div style="font-size: 0.72rem; font-weight: 700; color: var(--accent-cyan);">✓ Gate H2: Articulation Creases</div>
              <div style="font-size: 0.65rem; color: var(--text-secondary); margin-top: 2px;">DIP, PIP & MCP joint lines under physiological tension</div>
            </div>
            <div style="background: rgba(6, 182, 212, 0.08); border: 1px solid rgba(6, 182, 212, 0.25); border-radius: 6px; padding: 0.5rem;">
              <div style="font-size: 0.72rem; font-weight: 700; color: var(--accent-cyan);">✓ Gate H3: Ungual & Lunula Beds</div>
              <div style="font-size: 0.65rem; color: var(--text-secondary); margin-top: 2px;">Translucent nail plates with pale lunula crescents & natural eponychium</div>
            </div>
            <div style="background: rgba(6, 182, 212, 0.08); border: 1px solid rgba(6, 182, 212, 0.25); border-radius: 6px; padding: 0.5rem;">
              <div style="font-size: 0.72rem; font-weight: 700; color: var(--accent-cyan);">✓ Gate H4: Grip Tissue Blanching</div>
              <div style="font-size: 0.65rem; color: var(--text-secondary); margin-top: 2px;">${gripVal} — localized capillary ischemia at contact points</div>
            </div>
            <div style="background: rgba(6, 182, 212, 0.08); border: 1px solid rgba(6, 182, 212, 0.25); border-radius: 6px; padding: 0.5rem;">
              <div style="font-size: 0.72rem; font-weight: 700; color: var(--accent-cyan);">✓ Gate H5: 25+ Mutation Shield</div>
              <div style="font-size: 0.65rem; color: var(--text-secondary); margin-top: 2px;">${detailsVal}</div>
            </div>
          `;
        } else {
          handCard.style.display = 'none';
        }
      }

      // Render Cinema Anamorphic Optics & Flare Engine Live Telemetry
      const anaCard = document.getElementById('anamorphicCard');
      const isAnaActive = (document.getElementById('chkAnamorphic') && document.getElementById('chkAnamorphic').checked) ||
                          (data.metadata && data.metadata.is_anamorphic === true) ||
                          (data.parameters && data.parameters.anamorphic_optics_active === true);
      if (anaCard) {
        if (isAnaActive) {
          anaCard.style.display = 'block';
          const container = document.getElementById('anamorphicContainer');
          const sqVal = (document.getElementById('squeezeSelect') && document.getElementById('squeezeSelect').value !== 'default') ? document.getElementById('squeezeSelect').value : '2.0x Cinema Scope';
          const flareVal = (document.getElementById('streakFlareSelect') && document.getElementById('streakFlareSelect').value !== 'none') ? document.getElementById('streakFlareSelect').value.replace(/_/g, ' ').toUpperCase() : 'CYAN-BLUE HORIZONTAL STREAK';
          const irisVal = (document.getElementById('irisBladesSelect') && document.getElementById('irisBladesSelect').value !== 'default') ? document.getElementById('irisBladesSelect').value.replace(/_/g, ' ') : '14-blade circular diaphragm';

          container.innerHTML = `
            <div style="background: rgba(168, 85, 247, 0.08); border: 1px solid rgba(168, 85, 247, 0.25); border-radius: 6px; padding: 0.5rem;">
              <div style="font-size: 0.72rem; font-weight: 700; color: #c084fc;">Anamorphic Squeeze</div>
              <div style="font-size: 0.65rem; color: var(--text-secondary); margin-top: 2px;">${sqVal} horizontal compression</div>
            </div>
            <div style="background: rgba(168, 85, 247, 0.08); border: 1px solid rgba(168, 85, 247, 0.25); border-radius: 6px; padding: 0.5rem;">
              <div style="font-size: 0.72rem; font-weight: 700; color: #c084fc;">Oval Elliptical Bokeh</div>
              <div style="font-size: 0.65rem; color: var(--text-secondary); margin-top: 2px;">2:1 vertical oval out-of-focus blur discs</div>
            </div>
            <div style="background: rgba(168, 85, 247, 0.08); border: 1px solid rgba(168, 85, 247, 0.25); border-radius: 6px; padding: 0.5rem;">
              <div style="font-size: 0.72rem; font-weight: 700; color: #c084fc;">Horizontal Streak Flare</div>
              <div style="font-size: 0.65rem; color: var(--text-secondary); margin-top: 2px;">${flareVal} edge-to-edge ray emission</div>
            </div>
            <div style="background: rgba(168, 85, 247, 0.08); border: 1px solid rgba(168, 85, 247, 0.25); border-radius: 6px; padding: 0.5rem;">
              <div style="font-size: 0.72rem; font-weight: 700; color: #c084fc;">Diffraction Geometry</div>
              <div style="font-size: 0.65rem; color: var(--text-secondary); margin-top: 2px;">${irisVal} diffraction spikes</div>
            </div>
          `;
        } else {
          anaCard.style.display = 'none';
        }
      }

      // Render Commercial Advertising Suite Live Telemetry
      const adCard = document.getElementById('advertisingCard');
      const hasGobo = (document.getElementById('goboSelect') && document.getElementById('goboSelect').value !== 'none');
      const hasGrip = (document.getElementById('gripModifierSelect') && document.getElementById('gripModifierSelect').value !== 'none');
      const hasRatio = (document.getElementById('lightingRatioSelect') && document.getElementById('lightingRatioSelect').value !== 'default');
      const hasCopy = (document.getElementById('copySpaceSelect') && document.getElementById('copySpaceSelect').value !== 'none');
      const hasSafe = (document.getElementById('adSafeZoneSelect') && document.getElementById('adSafeZoneSelect').value !== 'none');
      const isAdActive = hasGobo || hasGrip || hasRatio || hasCopy || hasSafe || (data.metadata && data.metadata.copy_space);

      if (adCard) {
        if (isAdActive) {
          adCard.style.display = 'block';
          const container = document.getElementById('advertisingContainer');
          const goboText = hasGobo ? document.getElementById('goboSelect').value.replace(/_/g, ' ') : 'Clean unobstructed key';
          const gripText = hasGrip ? document.getElementById('gripModifierSelect').value.replace(/_/g, ' ') : 'Standard reflector';
          const ratioText = hasRatio ? document.getElementById('lightingRatioSelect').value : '4:1 contrast';
          const copyText = hasCopy ? document.getElementById('copySpaceSelect').value.replace(/_/g, ' ') : 'Full frame active subject';
          const safeText = hasSafe ? document.getElementById('adSafeZoneSelect').value.replace(/_/g, ' ') : 'Standard broadcast framing';

          container.innerHTML = `
            <div style="background: rgba(245, 158, 11, 0.08); border: 1px solid rgba(245, 158, 11, 0.25); border-radius: 6px; padding: 0.5rem;">
              <div style="font-size: 0.72rem; font-weight: 700; color: var(--accent-amber);">Gobo Projection Cookie</div>
              <div style="font-size: 0.65rem; color: var(--text-secondary); margin-top: 2px;">${goboText}</div>
            </div>
            <div style="background: rgba(245, 158, 11, 0.08); border: 1px solid rgba(245, 158, 11, 0.25); border-radius: 6px; padding: 0.5rem;">
              <div style="font-size: 0.72rem; font-weight: 700; color: var(--accent-amber);">Studio Grip Modifier</div>
              <div style="font-size: 0.65rem; color: var(--text-secondary); margin-top: 2px;">${gripText}</div>
            </div>
            <div style="background: rgba(245, 158, 11, 0.08); border: 1px solid rgba(245, 158, 11, 0.25); border-radius: 6px; padding: 0.5rem;">
              <div style="font-size: 0.72rem; font-weight: 700; color: var(--accent-amber);">Contrast Ratio</div>
              <div style="font-size: 0.65rem; color: var(--text-secondary); margin-top: 2px;">${ratioText} Key-to-Fill</div>
            </div>
            <div style="background: rgba(245, 158, 11, 0.08); border: 1px solid rgba(245, 158, 11, 0.25); border-radius: 6px; padding: 0.5rem;">
              <div style="font-size: 0.72rem; font-weight: 700; color: var(--accent-amber);">Copy-Space & Safe-Zone</div>
              <div style="font-size: 0.65rem; color: var(--text-secondary); margin-top: 2px;">${copyText} // ${safeText}</div>
            </div>
          `;
        } else {
          adCard.style.display = 'none';
        }
      }

      const grid = document.getElementById('specsGrid');
      grid.innerHTML = '';

      if (data.parameters) {
        for (const [key, val] of Object.entries(data.parameters)) {
          const item = document.createElement('div');
          item.className = 'spec-item';
          item.innerHTML = `<span class="spec-label">${key.replace(/_/g, ' ')}</span><span class="spec-value">${val}</span>`;
          grid.appendChild(item);
        }
      }

      if (data.metadata) {
        for (const [key, val] of Object.entries(data.metadata)) {
          if (typeof val === 'string' && val.length < 75) {
            const item = document.createElement('div');
            item.className = 'spec-item';
            item.innerHTML = `<span class="spec-label">${key.replace(/_/g, ' ')}</span><span class="spec-value">${val}</span>`;
            grid.appendChild(item);
          }
        }
      }
    }

    function copyPrompt(mode = 'unified') {
      let text = '';
      let msg = '';

      if (mode === 'unified') {
        text = currentPayload ? (currentPayload.unified_prompt || currentPayload.positive_prompt) : document.getElementById('positiveOutput').textContent;
        msg = "Copied All-in-One Prompt (with Anti-Artifact Shield)!";
      } else if (mode === 'positive') {
        text = currentPayload ? currentPayload.positive_prompt : '';
        msg = "Copied Optical Description only!";
      } else if (mode === 'negative') {
        text = currentPayload ? currentPayload.negative_prompt : '';
        msg = "Copied Anti-Artifact Shield only!";
      }

      if (!text) {
        text = document.getElementById('positiveOutput').textContent;
      }

      navigator.clipboard.writeText(text).then(() => {
        showToast(msg);
      }).catch(() => {
        showToast("Unable to copy to clipboard");
      });
    }

    function copyActivePrompt() {
      copyPrompt('unified');
    }

    function showToast(msg) {
      const toast = document.getElementById('toast');
      toast.textContent = msg;
      toast.classList.add('show');
      setTimeout(() => toast.classList.remove('show'), 2000);
    }

    let qwenRenderTimer = null;

    async function runLocalQwenGeneration() {
      const box = document.getElementById('localQwenResultBox');
      if (!box) return;
      box.style.display = 'block';
      if (qwenRenderTimer) {
        clearInterval(qwenRenderTimer);
        qwenRenderTimer = null;
      }
      const pyrScale = parseInt((document.getElementById('qwenPyramidScaleSelect') || {}).value || '4', 10);
      const hasRefImg = Boolean(typeof refData !== 'undefined' && refData && refData.active && (refData.absolute_path || refData.saved_path));
      let elapsedSec = 0;
      const updateWaitingBanner = () => {
        const refTag = hasRefImg ? ' • Reference Subject Lock' : '';
        const srTag = pyrScale === 4 ? ' • 4X Pro Camera SR (Remacri + UltraSharp + Skin Retouch)' : ' • 1X Native';
        const estSecs = pyrScale === 4 ? '~65s' : '~45s';
        box.innerHTML = `<div style="color: var(--accent-cyan); display:flex; justify-content:space-between; align-items:center; gap:0.5rem;">
          <span>⏳ Generating locally on Apple M5 Pro Metal GPU via Qwen-Image-2.1-Turbo${refTag}${srTag}...</span>
          <strong style="color: var(--accent-green); font-family: var(--font-mono); white-space:nowrap;">${elapsedSec}s / ${estSecs}</strong>
        </div>`;
      };
      updateWaitingBanner();
      qwenRenderTimer = setInterval(() => {
        elapsedSec += 1;
        updateWaitingBanner();
      }, 1000);

      try {
        if (typeof setTarget === 'function' && activeTarget !== 'qwen_image') {
          await setTarget('qwen_image');
        } else if (typeof compile === 'function') {
          await compile();
        }
        const promptText = (typeof currentPayload !== 'undefined' && currentPayload && currentPayload.positive_prompt)
          ? currentPayload.positive_prompt
          : ((document.getElementById('positiveOutput') && document.getElementById('positiveOutput').textContent) || '');
        const negText = (typeof currentPayload !== 'undefined' && currentPayload && currentPayload.negative_prompt)
          ? currentPayload.negative_prompt
          : '';
        const aspect = document.getElementById('aspectSelect') ? document.getElementById('aspectSelect').value : '1:1';
        const refImgPath = (typeof refData !== 'undefined' && refData && refData.active && (refData.absolute_path || refData.saved_path))
          ? (refData.absolute_path || refData.saved_path)
          : null;
        let qwenRefMode = null;
        if (refImgPath && typeof activeRefMode !== 'undefined') {
          qwenRefMode = 'restore_upscale';
          if (activeRefMode === 'sequential_recon') qwenRefMode = 'sequential_recon_4x';
          if (activeRefMode === 'depixelate') qwenRefMode = 'depixelate_gfx100rf';
          if (activeRefMode === 'transform') qwenRefMode = 'transform_adapt';
          if (activeRefMode === 'outpaint') qwenRefMode = 'outpaint_full_body';
          if (activeRefMode === 'product') qwenRefMode = 'product_lock';
        }
        const res = await fetch('/api/qwen-image/generate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            prompt: promptText,
            negative_prompt: negText,
            aspect_ratio: aspect,
            seed: Math.floor(Math.random() * 1000000),
            ref_image_path: refImgPath,
            ref_mode: qwenRefMode,
            apply_lightroom_pyramid: true,
            pyramid_scale: pyrScale
          })
        });
        const data = await res.json();
        if (qwenRenderTimer) {
          clearInterval(qwenRenderTimer);
          qwenRenderTimer = null;
        }
        if (!res.ok) throw new Error(data.error || 'Local Qwen-Image-2.1-Turbo generation failed');
        const encPath = encodeURIComponent(data.output_path || '');
        const dims = (data.output_dimensions || []).join('x');
        box.innerHTML = `
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.45rem;">
            <strong style="color: var(--accent-green);">✅ QWEN-IMAGE-2.1-TURBO LOCAL METAL RENDER COMPLETE (${dims} px in ${data.elapsed_seconds}s)</strong>
            <div style="display:flex; gap:0.4rem; flex-wrap:wrap;">
              <button type="button" onclick="sendQwenRenderToLaplacianLab(decodeURIComponent('${encPath}'))" style="background:rgba(139,92,246,0.22); border:1px solid #a78bfa; color:#c4b5fd; padding:2px 8px; border-radius:4px; font-size:0.68rem; font-family:var(--font-mono); cursor:pointer; font-weight:700;">🔺 Send to 4X Laplacian Lab</button>
              <a href="/api/photonqc/file?path=${encPath}&t=${Date.now()}" target="_blank" style="background:rgba(16,185,129,0.18); border:1px solid var(--accent-green); color:var(--accent-green); padding:2px 8px; border-radius:4px; font-size:0.68rem; text-decoration:none; font-weight:700;">👁️ View Full PNG</a>
              <a href="/api/photonqc/file?path=${encPath}&download=1" download style="background:rgba(6,182,212,0.18); border:1px solid var(--accent-cyan); color:var(--accent-cyan); padding:2px 8px; border-radius:4px; font-size:0.68rem; text-decoration:none; font-weight:700;">💾 Download PNG</a>
            </div>
          </div>
          <div style="font-size:0.68rem; color:var(--text-secondary);">Model: <code>${data.denoiser}</code> + <code>${data.llm_encoder}</code> • Saved on Mac: <code>${data.output_path}</code></div>
          <div style="margin-top:0.5rem; text-align:center;">
            <img src="/api/photonqc/file?path=${encPath}&t=${Date.now()}" style="max-width:100%; max-height:420px; border-radius:6px; border:1px solid var(--border-subtle);" alt="Qwen-Image-2.1-Turbo Local Output">
          </div>
        `;
      } catch (err) {
        if (qwenRenderTimer) {
          clearInterval(qwenRenderTimer);
          qwenRenderTimer = null;
        }
        box.innerHTML = `<div style="color: var(--accent-rose);">❌ Error: ${err.message}</div>`;
      }
    }

    let videoAuxState = { endImgPath: null, audioPath: null, lastVideoPath: null };
    let videoRenderTimer = null;

    async function refreshVideoEngineStatus() {
      const badge = document.getElementById('videoEngineStatusBadge');
      if (!badge) return;
      try {
        const res = await fetch('/api/video/status');
        if (!res.ok) return;
        const st = await res.json();
        const parts = [];
        parts.push(st.wan22_ready ? 'Wan2.2: READY' : 'Wan2.2: Missing');
        parts.push(st.ltx23_ready ? 'LTX-2.3: READY' : 'LTX-2.3: Missing');
        parts.push(st.ffmpeg_ready ? 'FFmpeg: OK' : 'FFmpeg: Missing');
        badge.textContent = parts.join(' • ');
        badge.style.color = st.ready ? 'var(--accent-green)' : 'var(--accent-amber)';
      } catch (e) {}
    }

    function uploadVideoEndFrame(event) {
      const file = event && event.target && event.target.files ? event.target.files[0] : null;
      if (!file) return;
      const reader = new FileReader();
      reader.onload = async (ev) => {
        try {
          const res = await fetch('/api/photonqc/upload-local-image', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ filename: file.name, data_url: ev.target.result })
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.error || 'Upload failed');
          videoAuxState.endImgPath = data.absolute_path || data.saved_path;
          const lbl = document.getElementById('videoEndImgLabel');
          if (lbl) lbl.textContent = file.name.slice(0, 18);
          showToast('End frame loaded: ' + file.name);
        } catch (err) {
          alert('End frame upload error: ' + err.message);
        }
      };
      reader.readAsDataURL(file);
    }

    function uploadVideoAudioFile(event) {
      const file = event && event.target && event.target.files ? event.target.files[0] : null;
      if (!file) return;
      const reader = new FileReader();
      reader.onload = async (ev) => {
        try {
          const res = await fetch('/api/video/upload-audio', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ filename: file.name, data_url: ev.target.result })
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.error || 'Audio upload failed');
          videoAuxState.audioPath = data.absolute_path || data.saved_path;
          const lbl = document.getElementById('videoAudioLabel');
          if (lbl) lbl.textContent = file.name.slice(0, 18);
          showToast('Audio track attached: ' + file.name);
        } catch (err) {
          alert('Audio upload error: ' + err.message);
        }
      };
      reader.readAsDataURL(file);
    }

    function renderVideoResultCard(data, titleLabel) {
      const box = document.getElementById('localVideoResultBox');
      if (!box) return;
      videoAuxState.lastVideoPath = data.output_path;
      const encPath = encodeURIComponent(data.output_path || '');
      const dims = (data.output_dimensions || []).join('x');
      const audTag = data.has_audio ? ('Audio: ' + (data.audio_codec || 'aac')) : 'Silent MP4';
      box.innerHTML = `
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.45rem; margin-bottom:0.45rem;">
          <strong style="color: var(--accent-green);">✅ ${titleLabel} (${dims}, ${data.duration_seconds}s, ${audTag})</strong>
          <div style="display:flex; gap:0.35rem; flex-wrap:wrap;">
            <button type="button" onclick="runLocalVideoGeneration(videoAuxState.lastVideoPath)" style="background:rgba(139,92,246,0.22); border:1px solid #a78bfa; color:#c4b5fd; padding:2px 8px; border-radius:4px; font-size:0.68rem; font-family:var(--font-mono); cursor:pointer; font-weight:700;">➕ Extend Clip</button>
            <button type="button" onclick="postEditLocalVideo('upscale_1080p')" style="background:rgba(245,158,11,0.2); border:1px solid var(--accent-amber); color:var(--accent-amber); padding:2px 8px; border-radius:4px; font-size:0.68rem; font-family:var(--font-mono); cursor:pointer; font-weight:700;">⚡ 1080p Upscale</button>
            <button type="button" onclick="promptVideoPostEdit()" style="background:rgba(16,185,129,0.18); border:1px solid var(--accent-green); color:var(--accent-green); padding:2px 8px; border-radius:4px; font-size:0.68rem; font-family:var(--font-mono); cursor:pointer; font-weight:700;">✂️ Trim / Speed / Mux Audio</button>
            <a href="/api/photonqc/file?path=${encPath}&download=1" download style="background:rgba(6,182,212,0.18); border:1px solid var(--accent-cyan); color:var(--accent-cyan); padding:2px 8px; border-radius:4px; font-size:0.68rem; text-decoration:none; font-weight:700;">💾 Download MP4</a>
          </div>
        </div>
        <div style="font-size:0.68rem; color:var(--text-secondary); margin-bottom:0.45rem;">
          Engine: <code>${data.method || data.engine}</code> • Upscaler: <code>${data.upscale_method || 'none'}</code> • Saved: <code>${data.output_path}</code>
        </div>
        <div style="text-align:center;">
          <video controls loop autoplay muted playsinline src="/api/photonqc/file?path=${encPath}&t=${Date.now()}" style="max-width:100%; max-height:440px; border-radius:6px; border:1px solid var(--border-subtle); background:#000;"></video>
        </div>
      `;
    }

    async function runLocalVideoGeneration(extendFromPath) {
      const box = document.getElementById('localVideoResultBox');
      if (!box) return;
      box.style.display = 'block';
      if (videoRenderTimer) {
        clearInterval(videoRenderTimer);
        videoRenderTimer = null;
      }
      const engine = (document.getElementById('videoEngineSelect') || {}).value || 'wan22';
      const quality = (document.getElementById('videoQualitySelect') || {}).value || 'fast_480p';
      const durSec = parseInt((document.getElementById('videoDurationSelect') || {}).value || '3', 10);
      const motionCue = ((document.getElementById('videoMotionInput') || {}).value || '').trim();
      const rawVideoAr = (document.getElementById('videoAspectSelect') || {}).value || 'auto';
      const sec03Ar = document.getElementById('aspectSelect') ? document.getElementById('aspectSelect').value : '16:9';
      const aspect = (rawVideoAr === 'follow_03') ? sec03Ar : rawVideoAr;
      const initImgPath = (!extendFromPath && typeof refData !== 'undefined' && refData && refData.active && (refData.absolute_path || refData.saved_path))
        ? (refData.absolute_path || refData.saved_path)
        : null;

      let elapsedSec = 0;
      const updateTimer = () => {
        const segNote = (!extendFromPath && durSec > 5) ? (' [' + Math.ceil(durSec / 5) + '×5s AUTO-CHAIN]') : '';
        const modeTxt = extendFromPath ? 'EXTENDING CLIP (+' + durSec + 's)' : ((initImgPath ? 'IMAGE-TO-VIDEO' : 'TEXT-TO-VIDEO') + segNote);
        box.innerHTML = `<div style="color: var(--accent-cyan); display:flex; justify-content:space-between; align-items:center; gap:0.5rem;">
          <span>⏳ Generating ${modeTxt} on Apple M5 Pro Metal GPU (${engine.toUpperCase()}, ${quality})...</span>
          <strong style="color: var(--accent-green); font-family: var(--font-mono); white-space:nowrap;">${elapsedSec}s</strong>
        </div>`;
      };
      updateTimer();
      videoRenderTimer = setInterval(() => {
        elapsedSec += 1;
        updateTimer();
      }, 1000);

      try {
        if (typeof compile === 'function') await compile();
        const compiledPrompt = (typeof currentPayload !== 'undefined' && currentPayload && currentPayload.positive_prompt)
          ? currentPayload.positive_prompt
          : ((document.getElementById('subjectInput') || {}).value || 'Cinematic scene');
        const fullPrompt = motionCue ? (motionCue + '. ' + compiledPrompt) : compiledPrompt;
        const negText = (typeof currentPayload !== 'undefined' && currentPayload && currentPayload.negative_prompt)
          ? currentPayload.negative_prompt
          : '';

        const res = await fetch('/api/video/generate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            prompt: fullPrompt,
            negative_prompt: negText,
            engine: engine,
            quality_tier: quality,
            aspect_ratio: aspect,
            duration_sec: durSec,
            seed: Math.floor(Math.random() * 1000000),
            init_image_path: initImgPath,
            end_image_path: videoAuxState.endImgPath,
            custom_audio_path: videoAuxState.audioPath,
            extend_from_video: extendFromPath || null
          })
        });
        const data = await res.json();
        if (videoRenderTimer) { clearInterval(videoRenderTimer); videoRenderTimer = null; }
        if (!res.ok) throw new Error(data.error || 'Video generation failed');
        renderVideoResultCard(data, 'LOCAL METAL VIDEO READY');
      } catch (err) {
        if (videoRenderTimer) { clearInterval(videoRenderTimer); videoRenderTimer = null; }
        box.innerHTML = `<div style="color: var(--accent-rose);">❌ Video Error: ${err.message}</div>`;
      }
    }

    async function postEditLocalVideo(action, opts) {
      if (!videoAuxState.lastVideoPath) {
        alert('Generate a video first.');
        return;
      }
      const box = document.getElementById('localVideoResultBox');
      box.innerHTML = `<div style="color: var(--accent-cyan);">⏳ Running ${action} on ${videoAuxState.lastVideoPath}...</div>`;
      try {
        const res = await fetch('/api/video/post-edit', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(Object.assign({
            input_video_path: videoAuxState.lastVideoPath,
            action: action,
            custom_audio_path: videoAuxState.audioPath
          }, opts || {}))
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Post-edit failed');
        renderVideoResultCard(data, 'POST-EDITED VIDEO READY');
      } catch (err) {
        box.innerHTML = `<div style="color: var(--accent-rose);">❌ Post-Edit Error: ${err.message}</div>`;
      }
    }

    function promptVideoPostEdit() {
      const startStr = prompt('Trim start seconds (0 for start):', '0');
      if (startStr === null) return;
      const endStr = prompt('Trim end seconds (leave blank for full length):', '');
      const speedStr = prompt('Playback speed (1.0 normal, 0.5 slow-mo, 1.5 faster):', '1.0');
      postEditLocalVideo('trim_audio', {
        trim_start_sec: parseFloat(startStr || '0') || 0.0,
        trim_end_sec: (endStr && endStr.trim()) ? parseFloat(endStr.trim()) : null,
        speed_factor: parseFloat(speedStr || '1.0') || 1.0
      });
    }

    document.addEventListener('DOMContentLoaded', () => { refreshVideoEngineStatus(); });

    function sendQwenRenderToLaplacianLab(imgPath) {
      openPhotonQCModal('pyramids');
      const inEl = document.getElementById('pqcPyrInput');
      const outEl = document.getElementById('pqcPyrOutput');
      if (inEl) inEl.value = imgPath;
      if (outEl) {
        const baseName = (imgPath || 'render.png').split('/').pop() || 'render.png';
        const parts = baseName.split('.');
        const stem = (parts.length > 1 ? parts.slice(0, -1).join('.') : parts[0]) || 'render';
        outEl.value = 'outputs/' + stem + '_pyramid_4x.png';
      }
    }

    let lastUpscaleReport = null;

    function openUpscalerModal() {
      document.getElementById('upscalerModal').classList.add('active');
    }

    function closeUpscalerModal() {
      document.getElementById('upscalerModal').classList.remove('active');
    }

    async function run102mpUpscale() {
      const inputPath = document.getElementById('upscaleInputPath').value.trim();
      if (!inputPath) {
        alert('Please provide a valid source image path.');
        return;
      }
      const outputPath = document.getElementById('upscaleOutputPath').value.trim() || null;
      const format = document.getElementById('upscaleFormat').value;
      const cleanup = document.getElementById('upscaleCleanup').checked;
      const sharpen = document.getElementById('upscaleSharpen').checked;

      const btn = document.getElementById('btnExecuteUpscale');
      const box = document.getElementById('upscaleStatusBox');
      const copyBtn = document.getElementById('btnCopyUpscaleReport');

      btn.disabled = true;
      btn.textContent = 'EXECUTING CONSERVATIVE 102MP RESTORATION...';
      box.innerHTML = '<div style="color: var(--accent-cyan);"><div class="pulse-dot" style="display:inline-block; margin-right: 6px;"></div> Staged Lanczos Upscaling & Neutral Micro-Softening in Progress...</div>';

      try {
        const resp = await fetch('/api/upscale-102mp', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            input_path: inputPath,
            output_path: outputPath,
            output_format: format,
            cleanup: cleanup,
            sharpening: sharpen
          })
        });
        const data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.error || 'Upscale failed');
        }

        lastUpscaleReport = data;
        copyBtn.style.display = 'inline-block';

        const exactRatio = data.exact_aspect_ratio_preserved;
        const validPass = data.validation_passed;

        box.innerHTML = `
          <div style="width: 100%; text-align: left; display: flex; flex-direction: column; gap: 0.75rem;">
            <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border-subtle); padding-bottom: 0.5rem;">
              <span style="font-weight: bold; color: ${validPass ? 'var(--accent-green)' : 'var(--accent-rose)'};">
                ${validPass ? '✅ RESTORATION & 102MP UPSCALE VERIFIED' : '⚠️ VALIDATION FAILED'}
              </span>
              <span class="brand-tag">${data.profile}</span>
            </div>

            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.5rem; font-size: 0.75rem;">
              <div><strong>Source:</strong> ${data.source_width}x${data.source_height} (${data.source_megapixels} MP)</div>
              <div><strong>Output:</strong> ${data.output_width}x${data.output_height} (${data.output_megapixels} MP)</div>
              <div><strong>Ratio Preservation:</strong> <span style="color: ${exactRatio ? 'var(--accent-green)' : 'var(--accent-rose)'}; font-weight: bold;">${exactRatio ? 'Exact Rational GCD Lock (Zero Drift)' : 'Drifted'}</span></div>
              <div><strong>File Size:</strong> ${data.file_size_mib_standard} MiB (${data.file_size_mb_custom_2048_divisor} MB_2048)</div>
              <div><strong>Stages:</strong> ${data.upscale_stages.length} staged passes</div>
              <div><strong>Format / Mode:</strong> ${data.output_format} (${data.output_mode})</div>
            </div>

            <div style="background: var(--bg-surface); padding: 0.5rem; border-radius: 4px; border: 1px solid var(--border-subtle); word-break: break-all; font-size: 0.72rem;">
              <strong>Saved:</strong> <code>${data.output_path}</code>
            </div>

            <div style="font-size: 0.68rem; color: var(--text-muted); max-height: 120px; overflow-y: auto; background: #000; padding: 0.5rem; border-radius: 4px;">
              <pre style="margin: 0; white-space: pre-wrap;">${JSON.stringify(data, null, 2)}</pre>
            </div>
          </div>
        `;
      } catch (err) {
        box.innerHTML = `<div style="color: var(--accent-rose);">❌ Error: ${err.message}</div>`;
      } finally {
        btn.disabled = false;
        btn.textContent = 'EXECUTE 102MP RESTORATION & UPSCALE';
      }
    }

    function copyUpscaleReport() {
      if (lastUpscaleReport) {
        navigator.clipboard.writeText(JSON.stringify(lastUpscaleReport, null, 2));
        showToast('Copied 102MP Audit JSON!');
      }
    }

    // =========================================================================
    // PHOTONQC AI PHOTOGRAPHY ENGINEERING PLATFORM INTEGRATION
    // =========================================================================
    let lastPhotonQCReport = null;
    let activePhotonQCTab = 'export';

    function openPhotonQCModal(tabName) {
      document.getElementById('photonqcModal').classList.add('active');
      if (tabName) {
        switchPhotonQCTab(tabName);
      }
      loadPhotonQCStatus();
    }

    function closePhotonQCModal() {
      document.getElementById('photonqcModal').classList.remove('active');
    }

    function openPhotonQCFromPrepress() {
      const paperVal = document.getElementById('paperProfileSelect') ? document.getElementById('paperProfileSelect').value : 'none';
      const printSizeVal = document.getElementById('printSizeSelect') ? document.getElementById('printSizeSelect').value : 'default';
      const mapPaper = {
        baryta: 'baryta_300ppi',
        matte_cotton: 'matte_300ppi',
        luster: 'baryta_300ppi',
        glossy: 'glossy_300ppi',
        canvas: 'canvas_240ppi'
      };
      const mappedProfile = mapPaper[paperVal] || 'baryta_300ppi';
      if (document.getElementById('pqcCalProfile')) {
        document.getElementById('pqcCalProfile').value = mappedProfile;
      }
      if (document.getElementById('pqcExportPaperProfile')) {
        document.getElementById('pqcExportPaperProfile').value = mapPaper[paperVal] || 'none';
      }
      if (printSizeVal && printSizeVal !== 'default' && printSizeVal.includes('x') && printSizeVal.includes('@')) {
        const [dims, ppiStr] = printSizeVal.split('@');
        const [wIn, hIn] = dims.split('x');
        if (document.getElementById('pqcCalWidthIn')) document.getElementById('pqcCalWidthIn').value = wIn;
        if (document.getElementById('pqcCalHeightIn')) document.getElementById('pqcCalHeightIn').value = hIn;
        if (document.getElementById('pqcExportSizeMode')) {
          document.getElementById('pqcExportSizeMode').value = 'inches';
          onPqcExportSizeModeChange();
        }
        if (document.getElementById('pqcExportWidthIn')) document.getElementById('pqcExportWidthIn').value = wIn;
        if (document.getElementById('pqcExportHeightIn')) document.getElementById('pqcExportHeightIn').value = hIn;
        if (document.getElementById('pqcExportPpi')) document.getElementById('pqcExportPpi').value = ppiStr;
      }
      openPhotonQCModal('calibrate');
    }

    function switchPhotonQCTab(tabName) {
      activePhotonQCTab = tabName;
      const tabs = ['export', 'restore', 'evaluate', 'calibrate', 'benchmark', 'pyramids'];
      tabs.forEach(t => {
        const btn = document.getElementById('pqcTabBtn_' + t);
        const panel = document.getElementById('pqcPanel_' + t);
        if (btn) btn.classList.toggle('active', t === tabName);
        if (panel) panel.style.display = (t === tabName) ? 'flex' : 'none';
      });
    }

    function onPqcExportSizeModeChange() {
      const mode = document.getElementById('pqcExportSizeMode').value;
      document.getElementById('pqcExportPixelsGroup').style.display = (mode === 'pixels') ? 'grid' : 'none';
      document.getElementById('pqcExportInchesGroup').style.display = (mode === 'inches') ? 'grid' : 'none';
    }

    function fillPhotonQCCanonicalAsset() {
      const examplePath = 'examples/rights-cleared-example.png';
      ['pqcExportInput', 'pqcRestoreInput', 'pqcEvalCandidate', 'pqcCalInput', 'pqcBenchGt', 'pqcPyrInput'].forEach(id => {
        const el = document.getElementById(id);
        if (el) el.value = examplePath;
      });
      showToast('Loaded canonical Gold-Case asset: examples/rights-cleared-example.png');
    }

    async function loadPhotonQCStatus() {
      const banner = document.getElementById('pqcStatusBanner');
      if (!banner) return;
      try {
        const res = await fetch('/api/photonqc/status');
        if (!res.ok) return;
        const data = await res.json();
        const dev = data.compute_device || {};
        const devLabel = dev.torch_available
          ? `${(dev.device || 'cpu').toUpperCase()} (PyTorch ${dev.torch_version || ''})`
          : 'CPU Reference (PIL)';
        const wCount = (data.weights || []).filter(w => w.available).length;
        banner.innerHTML = `
          <span>⚡ <strong>Compute:</strong> <span style="color: var(--accent-cyan);">${devLabel}</span></span>
          <span>🧬 <strong>Checkpoints:</strong> <span style="color: ${wCount > 0 ? 'var(--accent-green)' : 'var(--accent-amber)'};">${wCount}/2 Verified (.pth)</span></span>
          <span>🛡️ <strong>Governance:</strong> <span style="color: var(--accent-green);">${(data.registered_models || []).length} Models (SUPIR Blocked)</span></span>
          <span>🖨️ <strong>Profiles:</strong> ${(data.print_profiles || []).join(', ')}</span>
        `;
      } catch (e) {
        console.error('PhotonQC status error:', e);
      }
    }

    function renderPhotonQCResult(title, passed, summaryHtml, rawObj) {
      lastPhotonQCReport = rawObj;
      const copyBtn = document.getElementById('btnCopyPhotonQCReport');
      if (copyBtn) copyBtn.style.display = 'inline-block';
      const box = document.getElementById('photonqcStatusBox');
      const outFile = (rawObj && (rawObj.output_path || rawObj.output)) ? (rawObj.output_path || rawObj.output) : '';
      const downloadBarHtml = outFile ? `
        <div style="display: flex; align-items: center; justify-content: space-between; gap: 0.5rem; background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.35); border-radius: 6px; padding: 0.5rem 0.7rem;">
          <span style="font-size: 0.71rem; color: var(--accent-green); font-weight: 700;">✨ Master Image Saved Ready!</span>
          <div style="display: flex; gap: 0.45rem;">
            <a href="/api/photonqc/file?path=${encodeURIComponent(outFile)}" target="_blank" style="background: rgba(6, 182, 212, 0.2); border: 1px solid var(--accent-cyan); color: var(--accent-cyan); text-decoration: none; padding: 0.28rem 0.65rem; border-radius: 4px; font-size: 0.69rem; font-weight: 700;">👁️ View Image</a>
            <a href="/api/photonqc/file?path=${encodeURIComponent(outFile)}&amp;download=1" download style="background: var(--accent-green); color: #000; text-decoration: none; padding: 0.28rem 0.65rem; border-radius: 4px; font-size: 0.69rem; font-weight: 700;">💾 Download PNG</a>
          </div>
        </div>
      ` : '';
      box.innerHTML = `
        <div style="width: 100%; text-align: left; display: flex; flex-direction: column; gap: 0.75rem;">
          <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border-subtle); padding-bottom: 0.5rem;">
            <span style="font-weight: bold; color: ${passed ? 'var(--accent-green)' : 'var(--accent-rose)'};">
              ${passed ? '✅ ' : '⚠️ '}${title}
            </span>
            <span class="brand-tag">PHOTONQC v1.0</span>
          </div>
          ${downloadBarHtml}
          ${summaryHtml}
          <div style="font-size: 0.68rem; color: var(--text-muted); max-height: 170px; overflow-y: auto; background: #000; padding: 0.55rem; border-radius: 4px; border: 1px solid var(--border-subtle);">
            <pre style="margin: 0; white-space: pre-wrap;">${JSON.stringify(rawObj, null, 2)}</pre>
          </div>
        </div>
      `;
    }

    let activeBrowseTargetInputId = null;
    function triggerStudioFileBrowse(inputId) {
      activeBrowseTargetInputId = inputId;
      const picker = document.getElementById('globalStudioFilePicker');
      if (picker) {
        picker.value = '';
        picker.click();
      }
    }

    async function handleStudioFilePicked(event) {
      const file = event.target.files && event.target.files[0];
      if (!file || !activeBrowseTargetInputId) return;
      const targetEl = document.getElementById(activeBrowseTargetInputId);
      if (!targetEl) return;
      const prevVal = targetEl.value;
      targetEl.value = '⏳ Uploading ' + file.name + '...';
      try {
        const dataUrl = await new Promise((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(reader.result);
          reader.onerror = reject;
          reader.readAsDataURL(file);
        });
        const res = await fetch('/api/photonqc/upload-local-image', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ filename: file.name, data_url: dataUrl })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Upload failed');
        targetEl.value = data.saved_path;
        // Also auto-suggest an output filename matching the uploaded stem
        const stem = (data.stem || 'image');
        const autoOutMap = {
          pqcPyrInput: ['pqcPyrOutput', `outputs/${stem}_pyramid_refined.png`],
          pqcExportInput: ['pqcExportOutput', `outputs/${stem}_photonqc_export.png`],
          pqcRestoreInput: ['pqcRestoreOutput', `outputs/${stem}_photonqc_restored.png`]
        };
        if (autoOutMap[activeBrowseTargetInputId]) {
          const [outId, suggested] = autoOutMap[activeBrowseTargetInputId];
          const outEl = document.getElementById(outId);
          if (outEl) outEl.value = suggested;
        }
        showToast('Loaded file: ' + file.name);
      } catch (err) {
        targetEl.value = prevVal;
        alert('Could not load file: ' + err.message);
      }
    }

    function copyPhotonQCReport() {
      if (lastPhotonQCReport) {
        navigator.clipboard.writeText(JSON.stringify(lastPhotonQCReport, null, 2));
        showToast('Copied PhotonQC Telemetry JSON!');
      }
    }

    async function runPhotonQCExport() {
      const inputPath = document.getElementById('pqcExportInput').value.trim();
      const outputPath = document.getElementById('pqcExportOutput').value.trim();
      if (!inputPath || !outputPath) {
        alert('Please provide both Source Image Path and Output Path.');
        return;
      }
      const sizeMode = document.getElementById('pqcExportSizeMode').value;
      const payload = {
        input_path: inputPath,
        output_path: outputPath,
        ppi: parseInt(document.getElementById('pqcExportPpi').value || '300', 10),
        backend: document.getElementById('pqcExportBackend').value,
        crop_policy: document.getElementById('pqcExportCropPolicy').value,
        profile: document.getElementById('pqcExportPaperProfile').value === 'none' ? null : document.getElementById('pqcExportPaperProfile').value,
        output_sharpen: document.getElementById('pqcExportSharpen').checked,
        min_mib: parseFloat(document.getElementById('pqcExportMinMib').value || '0')
      };
      const maxMibStr = document.getElementById('pqcExportMaxMib').value.trim();
      if (maxMibStr) payload.max_mib = parseFloat(maxMibStr);

      if (sizeMode === 'pixels') {
        payload.width_px = parseInt(document.getElementById('pqcExportWidthPx').value || '4000', 10);
        payload.height_px = parseInt(document.getElementById('pqcExportHeightPx').value || '6000', 10);
      } else {
        payload.width_in = parseFloat(document.getElementById('pqcExportWidthIn').value || '16');
        payload.height_in = parseFloat(document.getElementById('pqcExportHeightIn').value || '24');
      }

      const box = document.getElementById('photonqcStatusBox');
      box.innerHTML = '<div style="color: var(--accent-cyan);">⏳ Executing PhotonQC Export &amp; Cryptographic Verification...</div>';
      try {
        const res = await fetch('/api/photonqc/export', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'PhotonQC Export failed');
        const summary = `
          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.45rem; font-size: 0.74rem;">
            <div><strong>Dimensions:</strong> ${(data.pixels || []).join('x')} (${data.megapixels} MP)</div>
            <div><strong>Backend:</strong> <span style="color: var(--accent-cyan);">${data.sr_backend}</span></div>
            <div><strong>Neural AI:</strong> ${data.model && data.model.is_neural_ai ? 'Yes (' + (data.model.device || 'mps') + ')' : 'No (Reference Lanczos)'}</div>
            <div><strong>Size:</strong> ${data.size_mib} MiB (${data.size_mb_decimal} MB) [Deflate L${data.png_compression_level}]</div>
            <div><strong>PPI Readback:</strong> ${(data.readback_ppi || []).join('x')}</div>
            <div><strong>Source Unmodified:</strong> <span style="color: var(--accent-green);">✓ Verified</span></div>
          </div>
          <div style="background: var(--bg-surface); padding: 0.45rem; border-radius: 4px; border: 1px solid var(--border-subtle); font-size: 0.7rem; word-break: break-all;">
            <div><strong>Output:</strong> <code>${data.output}</code></div>
            <div><strong>SHA-256:</strong> <code>${data.output_sha256}</code></div>
          </div>
        `;
        renderPhotonQCResult('PHOTONQC EXPORT & SHA-256 VERIFICATION PASSED', data.validation === 'passed', summary, data);
      } catch (err) {
        box.innerHTML = `<div style="color: var(--accent-rose);">❌ Error: ${err.message}</div>`;
      }
    }

    async function runPhotonQCRestore() {
      const inputPath = document.getElementById('pqcRestoreInput').value.trim();
      const outputPath = document.getElementById('pqcRestoreOutput').value.trim();
      if (!inputPath || !outputPath) {
        alert('Please provide Source Image Path and Output Path.');
        return;
      }
      const payload = {
        input_path: inputPath,
        output_path: outputPath,
        width_px: parseInt(document.getElementById('pqcRestoreWidthPx').value || '4000', 10),
        height_px: parseInt(document.getElementById('pqcRestoreHeightPx').value || '6000', 10),
        ppi: parseInt(document.getElementById('pqcRestorePpi').value || '300', 10),
        backend: document.getElementById('pqcRestoreBackend').value,
        deblock_strength: parseFloat(document.getElementById('pqcRestoreDeblock').value || '0.28'),
        unsharp_radius: parseFloat(document.getElementById('pqcRestoreRadius').value || '1.6'),
        unsharp_percent: parseInt(document.getElementById('pqcRestorePercent').value || '75', 10),
        unsharp_threshold: parseInt(document.getElementById('pqcRestoreThreshold').value || '2', 10),
        protect_smooth_gradients: document.getElementById('pqcRestoreProtectGradients').checked,
        protect_flat_black: document.getElementById('pqcRestoreProtectBlack').checked,
        use_laplacian_pyramid: document.getElementById('pqcRestoreLaplacian') ? document.getElementById('pqcRestoreLaplacian').checked : false
      };
      const box = document.getElementById('photonqcStatusBox');
      box.innerHTML = '<div style="color: var(--accent-cyan);">⏳ Running Source-Locked Restoration &amp; Flat-Black Lock...</div>';
      try {
        const res = await fetch('/api/photonqc/restore', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Restoration failed');
        const summary = `
          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.45rem; font-size: 0.74rem;">
            <div><strong>Dimensions:</strong> ${(data.pixels || []).join('x')} (${data.megapixels} MP)</div>
            <div><strong>Backend:</strong> <span style="color: var(--accent-cyan);">${data.sr_backend}</span></div>
            <div><strong>Size:</strong> ${data.size_mib} MiB</div>
            <div><strong>Transforms:</strong> ${(data.transforms || []).length} ops</div>
          </div>
          <div style="background: var(--bg-surface); padding: 0.45rem; border-radius: 4px; border: 1px solid var(--border-subtle); font-size: 0.7rem; word-break: break-all;">
            <div><strong>Output:</strong> <code>${data.output}</code></div>
            <div><strong>SHA-256:</strong> <code>${data.output_sha256}</code></div>
          </div>
        `;
        renderPhotonQCResult('SOURCE-LOCKED RESTORATION PASSED', data.validation === 'passed', summary, data);
      } catch (err) {
        box.innerHTML = `<div style="color: var(--accent-rose);">❌ Error: ${err.message}</div>`;
      }
    }

    async function runPhotonQCEvaluate() {
      const candidatePath = document.getElementById('pqcEvalCandidate').value.trim();
      if (!candidatePath) {
        alert('Please provide a Candidate Image Path.');
        return;
      }
      const refPath = document.getElementById('pqcEvalReference').value.trim() || null;
      const checkHeart = document.getElementById('pqcEvalHeart').checked;
      const checkFlatBlack = document.getElementById('pqcEvalFlatBlack').checked;
      const checkPyramids = document.getElementById('pqcEvalPyramids') ? document.getElementById('pqcEvalPyramids').checked : true;
      const box = document.getElementById('photonqcStatusBox');
      box.innerHTML = '<div style="color: var(--accent-cyan);">⏳ Computing Perceptual &amp; Gold-Case Invariant Metrics...</div>';
      try {
        const res = await fetch('/api/photonqc/evaluate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            candidate_path: candidatePath,
            reference_path: refPath,
            check_heart: checkHeart,
            check_flat_black: checkFlatBlack,
            check_pyramids: checkPyramids
          })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Evaluation failed');
        const heart = data.heart_gold_case;
        const fb = data.flat_black_background;
        const pyr = data.laplacian_pyramid_spectrum;
        const summary = `
          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.45rem; font-size: 0.74rem;">
            <div><strong>PSNR (dB):</strong> ${data.psnr_db !== null && data.psnr_db !== undefined ? data.psnr_db + ' dB' : 'Requires aligned GT'}</div>
            <div><strong>SSIM:</strong> ${data.ssim !== null && data.ssim !== undefined ? data.ssim : 'Requires aligned GT'}</div>
            <div><strong>Edge RMSE:</strong> ${data.edge_gradient_rmse !== undefined ? data.edge_gradient_rmse : 'N/A'}</div>
            <div><strong>Halo Overshoot:</strong> ${data.halo_overshoot_ratio !== undefined ? data.halo_overshoot_ratio : 'N/A'}</div>
            ${heart ? `<div><strong>Heart Symmetry IoU:</strong> <span style="color:${heart.passed ? 'var(--accent-green)' : 'var(--accent-rose)'};">${heart.bilateral_symmetry_iou} (${heart.passed ? 'PASS' : 'FAIL'})</span></div>` : ''}
            ${fb ? `<div><strong>Flat-Black Border:</strong> <span style="color:${fb.passed ? 'var(--accent-green)' : 'var(--accent-rose)'};">Max RGB=${fb.border_max_rgb} (${fb.passed ? 'PASS' : 'FAIL'})</span></div>` : ''}
            ${pyr ? `<div><strong>Pyramid Invertibility:</strong> <span style="color:var(--accent-cyan);">MSE=${pyr.reconstruction_mse} (${pyr.reconstruction_psnr_db} dB)</span></div>` : ''}
            ${pyr ? `<div><strong>Edge-Halo Audit:</strong> <span style="color:${pyr.halo_free_certified ? 'var(--accent-green)' : 'var(--accent-rose)'};">Idx=${pyr.edge_halo_overshoot_index} (${pyr.halo_free_certified ? 'HALO-FREE' : 'HALO DETECTED'})</span></div>` : ''}
          </div>
        `;
        const allOk = (!heart || heart.passed) && (!fb || fb.passed) && (!pyr || pyr.halo_free_certified);
        renderPhotonQCResult('PERCEPTUAL & GOLD-CASE EVALUATION COMPLETE', allOk, summary, data);
      } catch (err) {
        box.innerHTML = `<div style="color: var(--accent-rose);">❌ Error: ${err.message}</div>`;
      }
    }

    async function runPhotonQCInspect() {
      const candidatePath = document.getElementById('pqcEvalCandidate').value.trim();
      if (!candidatePath) {
        alert('Please provide an Image Path to inspect.');
        return;
      }
      const box = document.getElementById('photonqcStatusBox');
      box.innerHTML = '<div style="color: var(--accent-cyan);">⏳ Inspecting Image Geometry, Cryptographic Hash &amp; LittleCMS2 ICC Profile...</div>';
      try {
        const res = await fetch('/api/photonqc/inspect', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ input_path: candidatePath })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Inspection failed');
        const icc = data.icc || {};
        const summary = `
          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.45rem; font-size: 0.74rem;">
            <div><strong>Dimensions:</strong> ${data.width}x${data.height} (${data.mode} ${data.format})</div>
            <div><strong>DPI / PPI:</strong> ${data.dpi ? data.dpi.join('x') : 'None'}</div>
            <div><strong>Size:</strong> ${data.size_mib} MiB (${data.size_bytes} bytes)</div>
            <div><strong>ICC Profile:</strong> ${icc.present ? (icc.description || 'Embedded') : 'None'}</div>
          </div>
          <div style="background: var(--bg-surface); padding: 0.45rem; border-radius: 4px; border: 1px solid var(--border-subtle); font-size: 0.7rem; word-break: break-all;">
            <div><strong>SHA-256:</strong> <code>${data.sha256}</code></div>
          </div>
        `;
        renderPhotonQCResult('FORENSIC IMAGE & ICC INSPECTION', true, summary, data);
      } catch (err) {
        box.innerHTML = `<div style="color: var(--accent-rose);">❌ Error: ${err.message}</div>`;
      }
    }

    async function runPhotonQCCalibrate() {
      const inputPath = document.getElementById('pqcCalInput').value.trim();
      if (!inputPath) {
        alert('Please provide an Input / Anchor Image Path.');
        return;
      }
      const seriesRaw = document.getElementById('pqcCalSeries').value.trim();
      const seriesPaths = seriesRaw ? seriesRaw.split(',').map(s => s.trim()).filter(Boolean) : [];
      const payload = {
        input_path: inputPath,
        profile: document.getElementById('pqcCalProfile').value,
        width_in: parseFloat(document.getElementById('pqcCalWidthIn').value || '16'),
        height_in: parseFloat(document.getElementById('pqcCalHeightIn').value || '24'),
        destination_icc: document.getElementById('pqcCalDestIcc').value.trim() || null,
        series_paths: seriesPaths
      };
      const box = document.getElementById('photonqcStatusBox');
      box.innerHTML = '<div style="color: var(--accent-cyan);">⏳ Running LittleCMS2 ICC Soft-Proofing &amp; Series Cohesion Analysis...</div>';
      try {
        const res = await fetch('/api/photonqc/calibrate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Calibration failed');
        const sp = data.soft_proof || {};
        const sh = data.output_sharpening || {};
        const coh = data.series_cohesion;
        const summary = `
          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.45rem; font-size: 0.74rem;">
            <div><strong>Paper Profile:</strong> ${(data.profile && data.profile.name) || payload.profile}</div>
            <div><strong>Viewing Distance:</strong> ${data.viewing_distance_in} inches</div>
            <div><strong>Calibration Mode:</strong> <span style="color: var(--accent-cyan);">${sp.calibration_mode}</span></div>
            <div><strong>Output Sharpening:</strong> r=${sh.unsharp_radius}, p=${sh.unsharp_percent}%, th=${sh.unsharp_threshold}</div>
            ${sp.out_of_gamut_fraction !== null && sp.out_of_gamut_fraction !== undefined ? `<div><strong>Out-of-Gamut Fraction:</strong> ${(sp.out_of_gamut_fraction * 100).toFixed(2)}%</div>` : ''}
            ${coh ? `<div><strong>Series Cohesion:</strong> <span style="color:${coh.cohesion_passed ? 'var(--accent-green)' : 'var(--accent-rose)'};">${coh.cohesion_passed ? 'PASSED' : 'DRIFT DETECTED'} (${(coh.series_comparisons || []).length} frames)</span></div>` : ''}
          </div>
        `;
        renderPhotonQCResult('ICC PRINT CALIBRATION & SERIES COHESION COMPLETE', !coh || coh.cohesion_passed, summary, data);
      } catch (err) {
        box.innerHTML = `<div style="color: var(--accent-rose);">❌ Error: ${err.message}</div>`;
      }
    }

    async function runPhotonQCBenchmark() {
      const gtPath = document.getElementById('pqcBenchGt').value.trim();
      if (!gtPath) {
        alert('Please provide a Ground-Truth Image Path.');
        return;
      }
      const payload = {
        ground_truth_path: gtPath,
        output_dir: document.getElementById('pqcBenchOutDir').value.trim() || 'outputs/benchmark',
        scale_factor: parseInt(document.getElementById('pqcBenchScale').value || '4', 10),
        gaussian_blur_sigma: parseFloat(document.getElementById('pqcBenchBlur').value || '1.0'),
        noise_sigma: parseFloat(document.getElementById('pqcBenchNoise').value || '1.5')
      };
      const box = document.getElementById('photonqcStatusBox');
      box.innerHTML = '<div style="color: var(--accent-cyan);">⏳ Running Controlled Degradation SR Benchmark &amp; Rendering 4-Column Crop Panel...</div>';
      try {
        const res = await fetch('/api/photonqc/benchmark', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Benchmark failed');
        const methods = data.methods || {};
        const rows = Object.entries(methods).map(([k, v]) => `
          <tr>
            <td style="padding: 4px 6px; border-bottom: 1px solid var(--border-subtle);">${k}</td>
            <td style="padding: 4px 6px; border-bottom: 1px solid var(--border-subtle); color: var(--accent-cyan);">${v.psnr_db !== undefined && v.psnr_db !== null ? v.psnr_db + ' dB' : v.status}</td>
            <td style="padding: 4px 6px; border-bottom: 1px solid var(--border-subtle);">${v.ssim !== undefined && v.ssim !== null ? v.ssim : '-'}</td>
            <td style="padding: 4px 6px; border-bottom: 1px solid var(--border-subtle);">${v.edge_gradient_rmse !== undefined ? v.edge_gradient_rmse : '-'}</td>
          </tr>
        `).join('');
        const summary = `
          <table style="width: 100%; border-collapse: collapse; font-size: 0.72rem;">
            <thead>
              <tr style="color: var(--text-muted); text-align: left;">
                <th style="padding: 4px 6px; border-bottom: 1px solid var(--border-subtle);">Method</th>
                <th style="padding: 4px 6px; border-bottom: 1px solid var(--border-subtle);">PSNR</th>
                <th style="padding: 4px 6px; border-bottom: 1px solid var(--border-subtle);">SSIM</th>
                <th style="padding: 4px 6px; border-bottom: 1px solid var(--border-subtle);">Edge RMSE</th>
              </tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
          <div style="background: var(--bg-surface); padding: 0.45rem; border-radius: 4px; border: 1px solid var(--border-subtle); font-size: 0.7rem; word-break: break-all;">
            <div><strong>4-Column Crop Panel:</strong> <code>${data.comparison_panel || ''}</code></div>
          </div>
        `;
        renderPhotonQCResult('CONTROLLED DEGRADATION SR BENCHMARK COMPLETE', true, summary, data);
      } catch (err) {
        box.innerHTML = `<div style="color: var(--accent-rose);">❌ Error: ${err.message}</div>`;
      }
    }

    async function runPhotonQCFrequencySeparate() {
      const inputPath = document.getElementById('pqcPyrInput').value.trim();
      const outputPath = document.getElementById('pqcPyrOutput').value.trim();
      if (!inputPath || !outputPath) {
        alert('Please provide Source Image Path and Output Path.');
        return;
      }
      const payload = {
        input_path: inputPath,
        output_path: outputPath,
        scale_factor: parseInt(document.getElementById('pqcPyrScale') ? document.getElementById('pqcPyrScale').value : '4', 10),
        levels: parseInt(document.getElementById('pqcPyrLevels').value || '5', 10),
        lighting_smooth_blend: parseFloat(document.getElementById('pqcPyrLightingBlend').value || '0.16'),
        pore_band_gain: parseFloat(document.getElementById('pqcPyrPoreGain').value || '1.08'),
        meso_band_gain: parseFloat(document.getElementById('pqcPyrMesoGain').value || '1.10'),
        skin_retouch: parseFloat((document.getElementById('pqcPyrSkinRetouch') || {}).value || '0.45'),
        capture_sharpen: parseFloat((document.getElementById('pqcPyrCaptureSharpen') || {}).value || '0.65')
      };
      const box = document.getElementById('photonqcStatusBox');
      box.innerHTML = '<div style="color: var(--accent-cyan);">⏳ Running Lightroom-Grade YCbCr Optical 4X + Multi-Band Laplacian Pyramid Frequency Separation...</div>';
      try {
        const res = await fetch('/api/photonqc/frequency-separate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Frequency separation failed');
        const spec = data.spectrum || {};
        const bands = spec.band_rms_energy || {};
        const bandStr = Object.entries(bands).map(([k, v]) => `<code>${k}=${v}</code>`).join(' • ');
        const inDims = (data.input_dimensions || []).join('x');
        const outDims = (data.output_dimensions || []).join('x');
        const summary = `
          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.45rem; font-size: 0.74rem;">
            <div><strong>Resolution:</strong> <span style="color: var(--accent-green);">${inDims} &rarr; ${outDims} (${data.output_megapixels || ''} MP)</span></div>
            <div><strong>Invertibility PSNR:</strong> <span style="color: var(--accent-cyan);">${spec.reconstruction_psnr_db} dB (MSE=${spec.reconstruction_mse})</span></div>
            <div><strong>Halo Overshoot Index:</strong> ${spec.edge_halo_overshoot_index}</div>
            <div><strong>Halo-Free Certified:</strong> <span style="color: ${spec.halo_free_certified ? 'var(--accent-green)' : 'var(--accent-rose)'};">${spec.halo_free_certified ? '✓ YES (ZERO EDGE HALOS)' : '⚠️ NO'}</span></div>
          </div>
          <div style="background: var(--bg-surface); padding: 0.45rem; border-radius: 4px; border: 1px solid var(--border-subtle); font-size: 0.7rem; word-break: break-all;">
            <div><strong>Band Energy:</strong> ${bandStr}</div>
            <div style="margin-top:3px;"><strong>Output:</strong> <code>${data.output_path}</code></div>
            <div><strong>SHA-256:</strong> <code>${data.output_sha256}</code></div>
          </div>
        `;
        renderPhotonQCResult('LAPLACIAN PYRAMID FREQUENCY SEPARATION COMPLETE', Boolean(spec.halo_free_certified), summary, data);
      } catch (err) {
        box.innerHTML = `<div style="color: var(--accent-rose);">❌ Error: ${err.message}</div>`;
      }
    }

    async function runPhotonQCPyramidBlend() {
      const imageA = document.getElementById('pqcPyrInput').value.trim();
      const imageB = document.getElementById('pqcPyrSecondInput').value.trim() || imageA;
      const maskPath = document.getElementById('pqcPyrMaskInput').value.trim() || null;
      const outputPath = document.getElementById('pqcPyrOutput').value.trim();
      if (!imageA || !outputPath) {
        alert('Please provide Source Image A and Output Path.');
        return;
      }
      const payload = {
        image_a: imageA,
        image_b: imageB,
        mask_path: maskPath,
        output_path: outputPath,
        levels: parseInt(document.getElementById('pqcPyrLevels').value || '5', 10)
      };
      const box = document.getElementById('photonqcStatusBox');
      box.innerHTML = '<div style="color: var(--accent-cyan);">⏳ Executing Burt &amp; Adelson Multi-Band Laplacian Pyramid Seamless Blend...</div>';
      try {
        const res = await fetch('/api/photonqc/pyramid-blend', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Pyramid blend failed');
        const summary = `
          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.45rem; font-size: 0.74rem;">
            <div><strong>Dimensions:</strong> ${(data.dimensions || []).join('x')}</div>
            <div><strong>Pyramid Levels:</strong> ${data.levels} Bands</div>
            <div><strong>Naive Seam Gradient:</strong> ${data.seam_gradient_naive}</div>
            <div><strong>Pyramid Seam Gradient:</strong> <span style="color: var(--accent-green);">${data.seam_gradient_pyramid} (-${data.seam_harshness_reduction_pct}% seam harshness)</span></div>
          </div>
          <div style="background: var(--bg-surface); padding: 0.45rem; border-radius: 4px; border: 1px solid var(--border-subtle); font-size: 0.7rem; word-break: break-all;">
            <div><strong>Output:</strong> <code>${data.output_path}</code></div>
            <div><strong>SHA-256:</strong> <code>${data.output_sha256}</code></div>
          </div>
        `;
        renderPhotonQCResult('SEAMLESS MULTI-BAND LAPLACIAN PYRAMID BLEND COMPLETE', true, summary, data);
      } catch (err) {
        box.innerHTML = `<div style="color: var(--accent-rose);">❌ Error: ${err.message}</div>`;
      }
    }

    window.onload = init;
  </script>

  <!-- 102MP CONSERVATIVE RESTORATION MODAL -->
  <div class="modal-overlay" id="upscalerModal" onclick="if(event.target===this) closeUpscalerModal()">
    <div class="modal-content">
      <div class="modal-header">
        <div style="display: flex; align-items: center; gap: 0.75rem;">
          <div style="width: 28px; height: 28px; background: linear-gradient(135deg, var(--accent-cyan), var(--accent-blue)); border-radius: 6px; display: flex; align-items: center; justify-content: center; color: #000; font-weight: bold; font-size: 0.85rem;">🔬</div>
          <div>
            <div style="font-size: 0.95rem; font-weight: 700; letter-spacing: 0.05em; display: flex; align-items: center; gap: 0.5rem;">
              <span>PIL CONSERVATIVE 102MP RESTORATION LOCK</span>
              <span class="brand-tag">PLATINUM_NO_DRIFT</span>
            </div>
            <div style="font-size: 0.68rem; color: var(--text-muted); font-family: var(--font-mono);">
              Hardware-Locked 102,000,000 Px Conservative Resampling • PIL_ONLY No-Drift Architecture
            </div>
          </div>
        </div>
        <button onclick="closeUpscalerModal()" style="background: none; border: none; color: var(--text-muted); font-size: 1.4rem; cursor: pointer; padding: 0.2rem 0.5rem;">&times;</button>
      </div>

      <div class="modal-body">
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1.25rem;">
          <!-- Controls Column -->
          <div style="display: flex; flex-direction: column; gap: 1rem;">
            <div>
              <label class="spec-label" style="display: block; margin-bottom: 0.35rem;">Source Image File Path *</label>
              <input type="text" id="upscaleInputPath" placeholder="/path/to/source_image.jpg or png" style="width: 100%; background: var(--bg-input); border: 1px solid var(--border-subtle); border-radius: 6px; padding: 0.6rem 0.8rem; color: var(--text-primary); font-family: var(--font-mono); font-size: 0.75rem;">
            </div>

            <div>
              <label class="spec-label" style="display: block; margin-bottom: 0.35rem;">Output Destination Path (Optional)</label>
              <input type="text" id="upscaleOutputPath" placeholder="Leave blank for auto-named output next to source" style="width: 100%; background: var(--bg-input); border: 1px solid var(--border-subtle); border-radius: 6px; padding: 0.6rem 0.8rem; color: var(--text-primary); font-family: var(--font-mono); font-size: 0.75rem;">
            </div>

            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem;">
              <div>
                <label class="spec-label" style="display: block; margin-bottom: 0.35rem;">Target Format</label>
                <select id="upscaleFormat" style="width: 100%; background: var(--bg-input); border: 1px solid var(--border-subtle); border-radius: 6px; padding: 0.55rem 0.7rem; color: var(--text-primary); font-family: var(--font-mono); font-size: 0.75rem;">
                  <option value="JPEG">JPEG (4:4:4 Chroma, Q96)</option>
                  <option value="PNG">PNG (Level 6 Lossless)</option>
                  <option value="TIFF">TIFF (LZW Lossless)</option>
                </select>
              </div>
              <div>
                <label class="spec-label" style="display: block; margin-bottom: 0.35rem;">Target Megapixels</label>
                <input type="text" value="102.0 MP (Locked)" disabled style="width: 100%; background: rgba(255,255,255,0.03); border: 1px solid var(--border-subtle); border-radius: 6px; padding: 0.55rem 0.7rem; color: var(--accent-cyan); font-family: var(--font-mono); font-size: 0.75rem;">
              </div>
            </div>

            <div style="display: flex; flex-direction: column; gap: 0.5rem; background: var(--bg-canvas); border: 1px solid var(--border-subtle); border-radius: 6px; padding: 0.85rem;">
              <div style="font-size: 0.68rem; font-family: var(--font-mono); color: var(--accent-cyan); font-weight: 600; text-transform: uppercase;">🔒 Strict Policy Locks:</div>
              <label class="check-item">
                <input type="checkbox" id="upscaleCleanup" checked>
                <span>Region-neutral micro-softening (Gaussian blend 0.08)</span>
              </label>
              <label class="check-item">
                <input type="checkbox" id="upscaleSharpen" checked>
                <span>Single-pass UnsharpMask (r=0.75, p=42, th=5)</span>
              </label>
              <label class="check-item">
                <input type="checkbox" checked disabled>
                <span>Staged Lanczos Scaling (&le; 2.0x linear growth/stage)</span>
              </label>
              <label class="check-item">
                <input type="checkbox" checked disabled>
                <span>Exact GCD Rational Aspect Ratio (w*h0 == h*w0)</span>
              </label>
            </div>

            <button id="btnExecuteUpscale" onclick="run102mpUpscale()" style="width: 100%; background: linear-gradient(135deg, var(--accent-cyan), var(--accent-blue)); border: none; border-radius: 6px; padding: 0.75rem; color: #000; font-weight: 700; font-family: var(--font-sans); font-size: 0.85rem; cursor: pointer; letter-spacing: 0.04em; transition: all 0.2s;">
              EXECUTE 102MP RESTORATION & UPSCALE
            </button>
          </div>

          <!-- Audit & Output Column -->
          <div style="display: flex; flex-direction: column; gap: 0.85rem;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
              <span class="spec-label">Audit & Quality Control Telemetry</span>
              <button class="btn-action" onclick="copyUpscaleReport()" id="btnCopyUpscaleReport" style="display: none; padding: 0.25rem 0.6rem; font-size: 0.7rem;">Copy Audit JSON</button>
            </div>

            <div id="upscaleStatusBox" style="background: var(--bg-canvas); border: 1px solid var(--border-subtle); border-radius: 6px; padding: 1rem; min-height: 280px; display: flex; flex-direction: column; justify-content: center; align-items: center; text-align: center; color: var(--text-muted); font-size: 0.78rem; font-family: var(--font-mono);">
              Ready to process. Enter source image path and click Execute.
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- PHOTONQC AI PHOTOGRAPHY ENGINEERING PLATFORM MODAL -->
  <div class="modal-overlay" id="photonqcModal" onclick="if(event.target===this) closePhotonQCModal()">
    <div class="modal-content" style="max-width: 1060px;">
      <div class="modal-header">
        <div style="display: flex; align-items: center; gap: 0.75rem;">
          <div style="width: 30px; height: 30px; background: linear-gradient(135deg, #6366f1, #06b6d4); border-radius: 6px; display: flex; align-items: center; justify-content: center; color: #fff; font-weight: bold; font-size: 0.9rem;">⚡</div>
          <div>
            <div style="font-size: 0.96rem; font-weight: 700; letter-spacing: 0.04em; display: flex; align-items: center; gap: 0.5rem;">
              <span>PHOTONQC AI PHOTOGRAPHY ENGINEERING PLATFORM</span>
              <span class="brand-tag">PHOTOPIPE LAB v1.0</span>
            </div>
            <div style="font-size: 0.68rem; color: var(--text-muted); font-family: var(--font-mono);">
              Anti-Drift Neural SR (MPS/RRDBNet) • Print Geometry &amp; LittleCMS2 ICC Soft-Proofing • Perceptual &amp; Gold-Case Evaluation • SR Benchmark
            </div>
          </div>
        </div>
        <div style="display: flex; align-items: center; gap: 0.65rem;">
          <button type="button" class="pill-btn" style="font-size: 0.68rem; border-color: rgba(6, 182, 212, 0.5); color: var(--accent-cyan);" onclick="fillPhotonQCCanonicalAsset()">
            🎯 Load Canonical Asset (examples/rights-cleared-example.png)
          </button>
          <button onclick="closePhotonQCModal()" style="background: none; border: none; color: var(--text-muted); font-size: 1.4rem; cursor: pointer; padding: 0.2rem 0.5rem;">&times;</button>
        </div>
      </div>

      <div class="modal-body" style="gap: 1rem;">
        <!-- Live Hardware & Governance Banner -->
        <div id="pqcStatusBanner" style="display: flex; justify-content: space-between; flex-wrap: wrap; gap: 0.65rem; background: #080b10; border: 1px solid var(--border-subtle); border-radius: 6px; padding: 0.55rem 0.9rem; font-size: 0.7rem; font-family: var(--font-mono); color: var(--text-secondary);">
          <span>⚡ Initializing PhotonQC Hardware &amp; Governance Telemetry...</span>
        </div>

        <!-- 6-Tab Bar -->
        <div class="pqc-tabs">
          <button type="button" class="pqc-tab active" id="pqcTabBtn_export" onclick="switchPhotonQCTab('export')">🚀 1. Neural SR &amp; Print Export</button>
          <button type="button" class="pqc-tab" id="pqcTabBtn_restore" onclick="switchPhotonQCTab('restore')">🛡️ 2. Source-Locked Restoration</button>
          <button type="button" class="pqc-tab" id="pqcTabBtn_evaluate" onclick="switchPhotonQCTab('evaluate')">📊 3. Perceptual &amp; Gold-Case QC</button>
          <button type="button" class="pqc-tab" id="pqcTabBtn_calibrate" onclick="switchPhotonQCTab('calibrate')">🎨 4. ICC Calibration &amp; Series Cohesion</button>
          <button type="button" class="pqc-tab" id="pqcTabBtn_benchmark" onclick="switchPhotonQCTab('benchmark')">🔬 5. SR Degradation Benchmark</button>
          <button type="button" class="pqc-tab" id="pqcTabBtn_pyramids" onclick="switchPhotonQCTab('pyramids')">🔺 6. Laplacian Pyramids &amp; Frequency Lab</button>
        </div>

        <div style="display: grid; grid-template-columns: 1.08fr 0.92fr; gap: 1.25rem;">
          <!-- Left Column: Active Tab Controls -->
          <div>
            <!-- TAB 1: EXPORT -->
            <div id="pqcPanel_export" style="display: flex; flex-direction: column; gap: 0.75rem;">
              <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem;">
                <div>
                  <label class="spec-label" style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.25rem;">
                    <span>Source Image Path *</span>
                    <button type="button" onclick="triggerStudioFileBrowse('pqcExportInput')" style="background:rgba(6,182,212,0.18); border:1px solid var(--accent-cyan); color:var(--accent-cyan); border-radius:4px; padding:1px 7px; font-size:0.65rem; font-family:var(--font-mono); cursor:pointer; font-weight:700;">📂 Browse Mac...</button>
                  </label>
                  <input type="text" id="pqcExportInput" value="examples/rights-cleared-example.png" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Validated Output PNG Path *</label>
                  <input type="text" id="pqcExportOutput" value="outputs/photonqc_web_export.png" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
              </div>

              <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem;">
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Sizing Mode (Mutually Exclusive)</label>
                  <select id="pqcExportSizeMode" onchange="onPqcExportSizeModeChange()" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                    <option value="pixels" selected>Exact Pixel Dimensions (width_px &times; height_px)</option>
                    <option value="inches">Physical Print Geometry (inches &times; PPI)</option>
                  </select>
                </div>
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Target Density (PPI)</label>
                  <input type="number" id="pqcExportPpi" value="300" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
              </div>

              <div id="pqcExportPixelsGroup" style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem;">
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Target Width (px)</label>
                  <input type="number" id="pqcExportWidthPx" value="4000" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Target Height (px)</label>
                  <input type="number" id="pqcExportHeightPx" value="6000" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
              </div>

              <div id="pqcExportInchesGroup" style="display: none; grid-template-columns: 1fr 1fr; gap: 0.6rem;">
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Physical Width (inches)</label>
                  <input type="number" step="0.5" id="pqcExportWidthIn" value="16" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Physical Height (inches)</label>
                  <input type="number" step="0.5" id="pqcExportHeightIn" value="24" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
              </div>

              <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem;">
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Super-Resolution Backend</label>
                  <select id="pqcExportBackend" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:var(--accent-cyan); font-family:var(--font-mono); font-size:0.73rem;">
                    <option value="realesrgan_antidrift" selected>realesrgan_antidrift (Anti-Drift Neural Fusion MPS)</option>
                    <option value="realesrgan_native">realesrgan_native (PyTorch RRDBNet 4x)</option>
                    <option value="lanczos">lanczos (Reference Non-AI Baseline)</option>
                  </select>
                </div>
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Aspect-Ratio Policy</label>
                  <select id="pqcExportCropPolicy" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                    <option value="reject" selected>reject (Strict Ratio Lock — Never Stretch)</option>
                    <option value="center-crop">center-crop (Explicit Center Crop)</option>
                    <option value="pad-black">pad-black (Explicit Flat-Black Padding)</option>
                  </select>
                </div>
              </div>

              <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 0.6rem;">
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Paper Profile</label>
                  <select id="pqcExportPaperProfile" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                    <option value="baryta_300ppi" selected>baryta_300ppi</option>
                    <option value="matte_300ppi">matte_300ppi</option>
                    <option value="glossy_300ppi">glossy_300ppi</option>
                    <option value="canvas_240ppi">canvas_240ppi</option>
                    <option value="none">None</option>
                  </select>
                </div>
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Min MiB Floor</label>
                  <input type="number" step="0.5" id="pqcExportMinMib" value="0.0" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Max MiB Ceiling</label>
                  <input type="text" id="pqcExportMaxMib" placeholder="Optional" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
              </div>

              <label class="check-item" style="font-size: 0.74rem;">
                <input type="checkbox" id="pqcExportSharpen" checked>
                <span>Apply viewing-distance &amp; paper-medium scaled output sharpening</span>
              </label>

              <button type="button" onclick="runPhotonQCExport()" style="width:100%; background:linear-gradient(135deg, #6366f1, #06b6d4); border:none; border-radius:6px; padding:0.72rem; color:#fff; font-weight:700; font-size:0.8rem; cursor:pointer; letter-spacing:0.04em;">
                🚀 EXECUTE PHOTONQC VALIDATED EXPORT &amp; SHA-256 AUDIT
              </button>
            </div>

            <!-- TAB 2: RESTORE -->
            <div id="pqcPanel_restore" style="display: none; flex-direction: column; gap: 0.75rem;">
              <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem;">
                <div>
                  <label class="spec-label" style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.25rem;">
                    <span>Source Image Path *</span>
                    <button type="button" onclick="triggerStudioFileBrowse('pqcRestoreInput')" style="background:rgba(6,182,212,0.18); border:1px solid var(--accent-cyan); color:var(--accent-cyan); border-radius:4px; padding:1px 7px; font-size:0.65rem; font-family:var(--font-mono); cursor:pointer; font-weight:700;">📂 Browse Mac...</button>
                  </label>
                  <input type="text" id="pqcRestoreInput" value="examples/rights-cleared-example.png" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Restored Output Path *</label>
                  <input type="text" id="pqcRestoreOutput" value="outputs/photonqc_restored.png" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
              </div>

              <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 0.6rem;">
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Target Width (px)</label>
                  <input type="number" id="pqcRestoreWidthPx" value="4000" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Target Height (px)</label>
                  <input type="number" id="pqcRestoreHeightPx" value="6000" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">PPI</label>
                  <input type="number" id="pqcRestorePpi" value="300" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
              </div>

              <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem;">
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Scaling Backend</label>
                  <select id="pqcRestoreBackend" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:var(--accent-cyan); font-family:var(--font-mono); font-size:0.73rem;">
                    <option value="realesrgan_antidrift" selected>realesrgan_antidrift (Anti-Drift Neural Fusion)</option>
                    <option value="realesrgan_native">realesrgan_native (PyTorch RRDBNet 4x)</option>
                    <option value="lanczos">lanczos (Reference Non-AI)</option>
                  </select>
                </div>
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Smooth-Zone Deblock Strength</label>
                  <input type="number" step="0.02" id="pqcRestoreDeblock" value="0.28" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
              </div>

              <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 0.6rem;">
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Unsharp Radius</label>
                  <input type="number" step="0.1" id="pqcRestoreRadius" value="1.6" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Unsharp Percent</label>
                  <input type="number" id="pqcRestorePercent" value="75" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Threshold</label>
                  <input type="number" id="pqcRestoreThreshold" value="2" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
              </div>

              <div style="display: flex; gap: 1rem; flex-wrap: wrap;">
                <label class="check-item" style="font-size:0.73rem;"><input type="checkbox" id="pqcRestoreProtectGradients" checked> Protect Smooth Gradients</label>
                <label class="check-item" style="font-size:0.73rem;"><input type="checkbox" id="pqcRestoreProtectBlack" checked> Flat-Black #000000 Zero-Lock</label>
                <label class="check-item" style="font-size:0.73rem; color:var(--accent-cyan);"><input type="checkbox" id="pqcRestoreLaplacian" checked> Multi-Band Laplacian Pyramid Frequency Separation (Halo-Free)</label>
              </div>

              <button type="button" onclick="runPhotonQCRestore()" style="width:100%; background:linear-gradient(135deg, #059669, #10b981); border:none; border-radius:6px; padding:0.72rem; color:#fff; font-weight:700; font-size:0.8rem; cursor:pointer; letter-spacing:0.04em;">
                🛡️ EXECUTE SOURCE-LOCKED RESTORATION
              </button>
            </div>

            <!-- TAB 3: EVALUATE & INSPECT -->
            <div id="pqcPanel_evaluate" style="display: none; flex-direction: column; gap: 0.75rem;">
              <div>
                <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Candidate Image Path *</label>
                <input type="text" id="pqcEvalCandidate" value="examples/rights-cleared-example.png" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
              </div>
              <div>
                <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Aligned Ground-Truth Reference Path (Optional — Required for PSNR/SSIM/LPIPS/Edge RMSE)</label>
                <input type="text" id="pqcEvalReference" placeholder="Leave blank for Gold-Case only, or enter aligned reference path" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
              </div>

              <div style="background: var(--bg-canvas); border: 1px solid var(--border-subtle); border-radius: 6px; padding: 0.75rem; display: flex; flex-direction: column; gap: 0.45rem;">
                <div style="font-size:0.68rem; font-family:var(--font-mono); color:var(--accent-cyan); font-weight:700;">GOLD-CASE INVARIANT AUDITS</div>
                <label class="check-item" style="font-size:0.73rem;">
                  <input type="checkbox" id="pqcEvalHeart" checked>
                  <span>Frontal Red Cubic Heart Gold-Case Check (Symmetry IoU &ge; 0.95, 4-Side Unclipped Margins, Center Offset &le; 0.02)</span>
                </label>
                <label class="check-item" style="font-size:0.73rem;">
                  <input type="checkbox" id="pqcEvalFlatBlack" checked>
                  <span>Flat-Black Perimeter Border Integrity Check (Max Border RGB == 0, Exact Zero Fraction == 1.0)</span>
                </label>
                <label class="check-item" style="font-size:0.73rem; color:var(--accent-cyan);">
                  <input type="checkbox" id="pqcEvalPyramids" checked>
                  <span>Multi-Band Laplacian Pyramid Spectrum &amp; Step-Edge Halo Overshoot Audit (Certify Halo-Free &le; 0.15)</span>
                </label>
              </div>

              <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem;">
                <button type="button" onclick="runPhotonQCEvaluate()" style="background:linear-gradient(135deg, #2563eb, #06b6d4); border:none; border-radius:6px; padding:0.72rem; color:#fff; font-weight:700; font-size:0.76rem; cursor:pointer;">
                  📊 RUN PERCEPTUAL &amp; GOLD-CASE QC
                </button>
                <button type="button" onclick="runPhotonQCInspect()" style="background:rgba(255,255,255,0.08); border:1px solid var(--border-subtle); border-radius:6px; padding:0.72rem; color:#fff; font-weight:700; font-size:0.76rem; cursor:pointer;">
                  🔍 FORENSIC IMAGE &amp; ICC INSPECT
                </button>
              </div>
            </div>

            <!-- TAB 4: CALIBRATE -->
            <div id="pqcPanel_calibrate" style="display: none; flex-direction: column; gap: 0.75rem;">
              <div>
                <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Input / Exhibition Anchor Image Path *</label>
                <input type="text" id="pqcCalInput" value="examples/rights-cleared-example.png" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
              </div>

              <div style="display: grid; grid-template-columns: 1.2fr 0.9fr 0.9fr; gap: 0.6rem;">
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Print Paper Profile</label>
                  <select id="pqcCalProfile" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:var(--accent-rose); font-family:var(--font-mono); font-size:0.73rem;">
                    <option value="baryta_300ppi" selected>baryta_300ppi (Baryta Satin 300 PPI)</option>
                    <option value="matte_300ppi">matte_300ppi (Cotton Rag Matte 300 PPI)</option>
                    <option value="glossy_300ppi">glossy_300ppi (Exhibition Glossy 300 PPI)</option>
                    <option value="canvas_240ppi">canvas_240ppi (Archival Canvas 240 PPI)</option>
                  </select>
                </div>
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Print Width (in)</label>
                  <input type="number" step="0.5" id="pqcCalWidthIn" value="16" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Print Height (in)</label>
                  <input type="number" step="0.5" id="pqcCalHeightIn" value="24" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
              </div>

              <div>
                <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Measured Destination Printer/Paper ICC Profile Path (Optional — LittleCMS2 Soft-Proof)</label>
                <input type="text" id="pqcCalDestIcc" placeholder="Leave blank for honest planning_only_no_measured_icc mode, or provide .icc/.icm path" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
              </div>

              <div>
                <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Exhibition Series Image Paths (Optional comma-separated paths to compare vs Anchor)</label>
                <input type="text" id="pqcCalSeries" placeholder="e.g. examples/rights-cleared-example.png" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
              </div>

              <button type="button" onclick="runPhotonQCCalibrate()" style="width:100%; background:linear-gradient(135deg, #e11d48, #f59e0b); border:none; border-radius:6px; padding:0.72rem; color:#fff; font-weight:700; font-size:0.8rem; cursor:pointer; letter-spacing:0.04em;">
                🎨 EXECUTE ICC SOFT-PROOF &amp; SERIES COHESION CALIBRATION
              </button>
            </div>

            <!-- TAB 5: BENCHMARK -->
            <div id="pqcPanel_benchmark" style="display: none; flex-direction: column; gap: 0.75rem;">
              <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem;">
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Ground-Truth H Image Path *</label>
                  <input type="text" id="pqcBenchGt" value="examples/rights-cleared-example.png" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Benchmark Output Directory</label>
                  <input type="text" id="pqcBenchOutDir" value="outputs/benchmark" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
              </div>

              <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 0.6rem;">
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Scale Factor</label>
                  <input type="number" id="pqcBenchScale" value="4" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Gaussian PSF Blur (&sigma;)</label>
                  <input type="number" step="0.1" id="pqcBenchBlur" value="1.0" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Sensor Noise (&sigma;)</label>
                  <input type="number" step="0.1" id="pqcBenchNoise" value="1.5" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
              </div>

              <button type="button" onclick="runPhotonQCBenchmark()" style="width:100%; background:linear-gradient(135deg, #7c3aed, #2563eb); border:none; border-radius:6px; padding:0.72rem; color:#fff; font-weight:700; font-size:0.8rem; cursor:pointer; letter-spacing:0.04em;">
                🔬 EXECUTE CONTROLLED DEGRADATION SR BENCHMARK &amp; CROP PANEL
              </button>
            </div>

            <!-- TAB 6: LAPLACIAN PYRAMIDS & FREQUENCY SEPARATION LAB -->
            <div id="pqcPanel_pyramids" style="display: none; flex-direction: column; gap: 0.75rem;">
              <div style="background: rgba(6, 182, 212, 0.08); border: 1px solid rgba(6, 182, 212, 0.3); border-radius: 6px; padding: 0.65rem 0.8rem; font-size: 0.71rem; color: var(--text-secondary);">
                <strong style="color: var(--accent-cyan);">🔺 Burt &amp; Adelson (1983) / OpenCV 5&times;5 Multi-Band Laplacian Pyramid Engine:</strong>
                Separates low-frequency illumination envelopes (<code>G_N</code>) from high-frequency epidermal pore &amp; hair bands (<code>L_0, L_1</code>) to harmonize synthetic portrait lighting and blend composites cleanly <strong>with zero step-edge halos</strong>.
              </div>

              <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem;">
                <div>
                  <label class="spec-label" style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.25rem;">
                    <span>Primary Portrait / Source Image A *</span>
                    <button type="button" onclick="triggerStudioFileBrowse('pqcPyrInput')" style="background:rgba(6,182,212,0.18); border:1px solid var(--accent-cyan); color:var(--accent-cyan); border-radius:4px; padding:1px 7px; font-size:0.65rem; font-family:var(--font-mono); cursor:pointer; font-weight:700;">📂 Browse Mac...</button>
                  </label>
                  <input type="text" id="pqcPyrInput" value="examples/rights-cleared-example.png" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Output PNG Path *</label>
                  <input type="text" id="pqcPyrOutput" value="outputs/photonqc_pyramid_out.png" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
              </div>

              <div style="display: grid; grid-template-columns: 1.5fr 0.7fr 0.7fr 0.7fr 0.7fr; gap: 0.5rem;">
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Super-Resolution Scale</label>
                  <select id="pqcPyrScale" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.55rem; color:var(--accent-green); font-family:var(--font-mono); font-size:0.71rem; font-weight:700;">
                    <option value="4" selected>4x Lightroom-Grade YCbCr Optical + Pyramid (16x Pixels)</option>
                    <option value="2">2x Lightroom-Grade YCbCr Optical + Pyramid (4x Pixels)</option>
                    <option value="1">1x Native Resolution (No Upscale)</option>
                  </select>
                </div>
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Levels</label>
                  <input type="number" min="1" max="8" id="pqcPyrLevels" value="5" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.5rem; color:var(--accent-cyan); font-family:var(--font-mono); font-size:0.73rem;">
                </div>
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Light Smooth</label>
                  <input type="number" step="0.02" id="pqcPyrLightingBlend" value="0.16" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.5rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Pore (L0)</label>
                  <input type="number" step="0.02" id="pqcPyrPoreGain" value="1.08" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.5rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;">Meso (L1)</label>
                  <input type="number" step="0.02" id="pqcPyrMesoGain" value="1.10" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.5rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
              </div>
              <div style="display:grid; grid-template-columns: 1fr 1fr; gap:0.6rem; margin-top:0.6rem;">
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;" title="Frequency-separation skin retouch on blemish/mottling bands only. Pores and hair stay tack-sharp. 0 = off, 0.9 = strong.">Skin Retouch (0-0.9)</label>
                  <input type="number" step="0.05" min="0" max="0.9" id="pqcPyrSkinRetouch" value="0.45" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.5rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
                <div>
                  <label class="spec-label" style="display:block; margin-bottom:0.25rem;" title="Output-resolution capture sharpening (halo-clamped).">Capture Sharpen</label>
                  <input type="number" step="0.05" min="0" max="1.5" id="pqcPyrCaptureSharpen" value="0.65" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.5rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
              </div>

              <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem;">
                <div>
                  <label class="spec-label" style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.25rem;">
                    <span>Secondary Image B (Optional)</span>
                    <button type="button" onclick="triggerStudioFileBrowse('pqcPyrSecondInput')" style="background:rgba(139,92,246,0.18); border:1px solid #a78bfa; color:#c4b5fd; border-radius:4px; padding:1px 7px; font-size:0.65rem; font-family:var(--font-mono); cursor:pointer; font-weight:700;">📂 Browse Mac...</button>
                  </label>
                  <input type="text" id="pqcPyrSecondInput" placeholder="Leave blank to test self-blend or provide 2nd image path" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
                <div>
                  <label class="spec-label" style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.25rem;">
                    <span>Blend Mask Image (Optional)</span>
                    <button type="button" onclick="triggerStudioFileBrowse('pqcPyrMaskInput')" style="background:rgba(139,92,246,0.18); border:1px solid #a78bfa; color:#c4b5fd; border-radius:4px; padding:1px 7px; font-size:0.65rem; font-family:var(--font-mono); cursor:pointer; font-weight:700;">📂 Browse Mac...</button>
                  </label>
                  <input type="text" id="pqcPyrMaskInput" placeholder="Optional grayscale mask PNG path" style="width:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:6px; padding:0.5rem 0.7rem; color:#fff; font-family:var(--font-mono); font-size:0.73rem;">
                </div>
              </div>

              <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem;">
                <button type="button" onclick="runPhotonQCFrequencySeparate()" style="background:linear-gradient(135deg, #06b6d4, #3b82f6); border:none; border-radius:6px; padding:0.72rem; color:#000; font-weight:700; font-size:0.75rem; cursor:pointer;">
                  🔺 RUN HALO-FREE FREQUENCY SEPARATION
                </button>
                <button type="button" onclick="runPhotonQCPyramidBlend()" style="background:linear-gradient(135deg, #8b5cf6, #ec4899); border:none; border-radius:6px; padding:0.72rem; color:#fff; font-weight:700; font-size:0.75rem; cursor:pointer;">
                  🧬 RUN SEAMLESS MULTI-BAND PYRAMID BLEND
                </button>
              </div>
            </div>
          </div>

          <!-- Right Column: PhotonQC Verification & Audit Telemetry -->
          <div style="display: flex; flex-direction: column; gap: 0.65rem;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
              <span class="spec-label">PhotonQC Cryptographic &amp; Perceptual Telemetry</span>
              <button class="btn-action" onclick="copyPhotonQCReport()" id="btnCopyPhotonQCReport" style="display: none; padding: 0.22rem 0.6rem; font-size: 0.7rem;">Copy Telemetry JSON</button>
            </div>
            <div id="photonqcStatusBox" style="background: var(--bg-canvas); border: 1px solid var(--border-subtle); border-radius: 6px; padding: 1rem; min-height: 310px; display: flex; flex-direction: column; justify-content: center; align-items: center; text-align: center; color: var(--text-muted); font-size: 0.76rem; font-family: var(--font-mono);">
              Select any PhotonQC engineering tab on the left and click Execute.
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
  <input type="file" id="globalStudioFilePicker" accept="image/*" style="display:none;" onchange="handleStudioFilePicked(event)">
</body>
</html>
"""


class StudioAPIHandler(BaseHTTPRequestHandler):
    """HTTP Request Handler serving both the studio UI and the JSON REST API."""

    compiler_cache: dict[str, OpticalCompiler] = {}

    def get_compiler(self, profile: str) -> OpticalCompiler:
        """Cache or instantiate OpticalCompiler for the requested profile."""
        if profile not in self.compiler_cache:
            self.compiler_cache[profile] = OpticalCompiler(profile=profile)
        return self.compiler_cache[profile]

    def log_message(self, format: str, *args: Any) -> None:
        """Custom clean logging to stderr."""
        sys.stderr.write(f"[Studio Web] {self.address_string()} - {format % args}\n")

    def _resolve_studio_path(self, raw_path: str) -> Any:
        """Resolve relative studio paths against repository root regardless of process cwd."""
        from pathlib import Path

        repo_root = Path(__file__).resolve().parent.parent
        p = Path(str(raw_path).strip()).expanduser()
        if not p.is_absolute():
            p = (repo_root / p).resolve()
        else:
            p = p.resolve()
            # If started with cwd=/ and an accidental /uploads/ or /outputs/ or /examples/ path was formed, remap to repo_root
            for prefix in ("/uploads/", "/outputs/", "/examples/"):
                if str(p).startswith(prefix) and not p.exists():
                    remapped = (repo_root / str(p).lstrip("/")).resolve()
                    if remapped.exists() or prefix == "/outputs/":
                        return remapped
        return p

    def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
        """Helper to send JSON response with appropriate headers."""
        response_body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(response_body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(response_body)

    def do_OPTIONS(self) -> None:
        """Handle CORS pre-flight requests."""
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        """Serve root UI, profile lists, or health checks."""
        parsed_path = self.path.split("?")[0]

        if parsed_path in ("/", "/index.html"):
            content = HTML_TEMPLATE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        if parsed_path == "/api/profiles":
            profiles = list_available_profiles()
            self._send_json(profiles)
            return

        if parsed_path == "/api/health":
            self._send_json({"status": "ok", "version": "2.1.0"})
            return

        if parsed_path == "/api/qwen-image/status":
            try:
                from .qwen_engine import get_qwen_engine_status

                self._send_json(get_qwen_engine_status())
            except Exception as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if parsed_path == "/api/video/status":
            try:
                from .video_engine import get_video_engine_status

                self._send_json(get_video_engine_status())
            except Exception as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if parsed_path == "/api/vision/status":
            try:
                from .vision_advisor import get_vision_status

                self._send_json(get_vision_status())
            except Exception as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if parsed_path == "/api/photonqc/status":
            try:
                from pathlib import Path
                from photonqc.licensing import MODEL_GOVERNANCE_REGISTRY
                from photonqc.neural_sr import detect_compute_device, sha256_checkpoint

                repo_root = Path(__file__).resolve().parent.parent
                weights_dir = repo_root / "external" / "Real-ESRGAN" / "weights"
                weights_info = []
                for w_name in ("RealESRGAN_x4plus.pth", "RealESRNet_x4plus.pth"):
                    wp = weights_dir / w_name
                    exists = wp.is_file()
                    weights_info.append(
                        {
                            "name": w_name,
                            "path": str(wp),
                            "available": exists,
                            "sha256": sha256_checkpoint(wp) if exists else None,
                        }
                    )
                self._send_json(
                    {
                        "status": "ok",
                        "photonqc_version": "1.0.0",
                        "compute_device": detect_compute_device(),
                        "weights": weights_info,
                        "registered_models": [spec.to_dict() for spec in MODEL_GOVERNANCE_REGISTRY.values()],
                        "print_profiles": ["baryta_300ppi", "matte_300ppi", "glossy_300ppi", "canvas_240ppi"],
                        "canonical_example": str(repo_root / "examples" / "rights-cleared-example.png"),
                    }
                )
            except Exception as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if parsed_path == "/api/photonqc/file":
            try:
                from pathlib import Path
                from urllib.parse import parse_qs, urlparse

                qs = parse_qs(urlparse(self.path).query)
                raw_path = (qs.get("path") or [""])[0]
                if not raw_path:
                    self.send_error(HTTPStatus.BAD_REQUEST, "Missing path query parameter")
                    return
                fp = self._resolve_studio_path(raw_path)
                allowed_exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".mp4", ".webm", ".avi", ".wav", ".mp3", ".m4a")
                if not fp.is_file() or fp.suffix.lower() not in allowed_exts:
                    self.send_error(HTTPStatus.NOT_FOUND, "Media file not found")
                    return
                mime_map = {
                    ".png": "image/png",
                    ".jpg": "image/jpeg",
                    ".jpeg": "image/jpeg",
                    ".tif": "image/tiff",
                    ".tiff": "image/tiff",
                    ".webp": "image/webp",
                    ".mp4": "video/mp4",
                    ".webm": "video/webm",
                    ".avi": "video/x-msvideo",
                    ".wav": "audio/wav",
                    ".mp3": "audio/mpeg",
                    ".m4a": "audio/mp4",
                }
                data_bytes = fp.read_bytes()
                total_len = len(data_bytes)
                mime_type = mime_map.get(fp.suffix.lower(), "application/octet-stream")
                range_hdr = self.headers.get("Range")
                if range_hdr and range_hdr.startswith("bytes="):
                    byte_spec = range_hdr.split("=", 1)[1].split(",")[0].strip()
                    start_str, _, end_str = byte_spec.partition("-")
                    start = int(start_str) if start_str else 0
                    end = int(end_str) if end_str else total_len - 1
                    start = max(0, min(start, total_len - 1))
                    end = max(start, min(end, total_len - 1))
                    chunk = data_bytes[start : end + 1]
                    self.send_response(HTTPStatus.PARTIAL_CONTENT)
                    self.send_header("Content-Type", mime_type)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total_len}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mime_type)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(total_len))
                if (qs.get("download") or ["0"])[0] == "1":
                    self.send_header("Content-Disposition", f'attachment; filename="{fp.name}"')
                self.end_headers()
                self.wfile.write(data_bytes)
            except Exception as err:
                self.send_error(HTTPStatus.BAD_REQUEST, str(err))
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def do_POST(self) -> None:
        """Handle compilation requests via REST API."""
        parsed_path = self.path.split("?")[0]

        allowed_post_paths = (
            "/api/compile",
            "/api/upscale-102mp",
            "/api/export-closed-loop",
            "/api/recon-4x",
            "/api/png-lock-upscale",
            "/api/recommend-rigs",
            "/api/vision/analyze",
            "/api/sequential-recon-4x",
            "/api/photonqc/export",
            "/api/photonqc/restore",
            "/api/photonqc/evaluate",
            "/api/photonqc/inspect",
            "/api/photonqc/calibrate",
            "/api/photonqc/benchmark",
            "/api/photonqc/frequency-separate",
            "/api/photonqc/pyramid-blend",
            "/api/photonqc/upload-local-image",
            "/api/qwen-image/generate",
            "/api/video/generate",
            "/api/video/post-edit",
            "/api/video/upload-audio",
        )
        if parsed_path not in allowed_post_paths:
            self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")
            return

        try:
            content_length = int(self.headers.get("Content-Length", 0))
            body_bytes = self.rfile.read(content_length)
            body = json.loads(body_bytes.decode("utf-8"))
        except Exception as err:
            self._send_json({"error": f"Invalid JSON payload: {err}"}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed_path == "/api/qwen-image/generate":
            prompt_str = str(body.get("prompt") or "").strip()
            if not prompt_str:
                self._send_json({"error": "Missing required 'prompt'"}, status=HTTPStatus.BAD_REQUEST)
                return
            try:
                from pathlib import Path
                import time
                from .qwen_engine import run_qwen_image_local

                repo_root = Path(__file__).resolve().parent.parent
                out_str = body.get("output_path") or str(
                    repo_root / "outputs" / f"qwen_image_2_1_{int(time.time())}.png"
                )
                res = run_qwen_image_local(
                    prompt=prompt_str,
                    output_path=out_str,
                    negative_prompt=str(body.get("negative_prompt") or ""),
                    aspect_ratio=str(body.get("aspect_ratio") or "1:1"),
                    width=int(body["width"]) if body.get("width") is not None else None,
                    height=int(body["height"]) if body.get("height") is not None else None,
                    steps=int(body["steps"]) if body.get("steps") is not None else None,
                    cfg_scale=float(body["cfg_scale"]) if body.get("cfg_scale") is not None else None,
                    seed=int(body.get("seed", 42)),
                    ref_image_path=body.get("ref_image_path"),
                    ref_mode=body.get("ref_mode"),
                    apply_lightroom_pyramid=bool(body.get("apply_lightroom_pyramid", True)),
                    pyramid_scale=int(body.get("pyramid_scale", 1)),
                )
                self._send_json(res)
            except Exception as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed_path == "/api/video/generate":
            prompt_str = str(body.get("prompt") or "").strip()
            if not prompt_str:
                self._send_json({"error": "Missing required 'prompt'"}, status=HTTPStatus.BAD_REQUEST)
                return
            try:
                from pathlib import Path
                import time
                from .video_engine import run_video_generation_local

                repo_root = Path(__file__).resolve().parent.parent
                engine = str(body.get("engine") or "wan22").strip().lower()
                out_str = body.get("output_path") or str(
                    repo_root / "outputs" / f"video_{engine}_{int(time.time())}.mp4"
                )
                init_p = self._resolve_studio_path(body["init_image_path"]) if body.get("init_image_path") else None
                end_p = self._resolve_studio_path(body["end_image_path"]) if body.get("end_image_path") else None
                aud_p = self._resolve_studio_path(body["custom_audio_path"]) if body.get("custom_audio_path") else None
                ext_p = self._resolve_studio_path(body["extend_from_video"]) if body.get("extend_from_video") else None
                out_p = self._resolve_studio_path(out_str)
                res = run_video_generation_local(
                    prompt=prompt_str,
                    output_path=out_p,
                    engine=engine,
                    negative_prompt=str(body.get("negative_prompt") or ""),
                    aspect_ratio=str(body.get("aspect_ratio") or "16:9"),
                    quality_tier=str(body.get("quality_tier") or "fast_480p"),
                    duration_sec=int(body.get("duration_sec", 3)),
                    seed=int(body.get("seed", 42)),
                    init_image_path=init_p,
                    end_image_path=end_p,
                    custom_audio_path=aud_p,
                    extend_from_video=ext_p,
                )
                self._send_json(res)
            except Exception as err:
                sys.stderr.write(f"[Studio Video Error] /api/video/generate: {err}\n")
                sys.stderr.flush()
                self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed_path == "/api/video/post-edit":
            in_str = body.get("input_video_path")
            if not in_str:
                self._send_json({"error": "Missing required 'input_video_path'"}, status=HTTPStatus.BAD_REQUEST)
                return
            try:
                from pathlib import Path
                import time
                from .video_engine import post_edit_video_local

                in_p = self._resolve_studio_path(str(in_str))
                act = str(body.get("action") or "trim_audio")
                out_str = body.get("output_path") or str(
                    in_p.parent / f"{in_p.stem}_{act}_{int(time.time())}.mp4"
                )
                out_p = self._resolve_studio_path(out_str)
                aud_p = self._resolve_studio_path(body["custom_audio_path"]) if body.get("custom_audio_path") else None
                res = post_edit_video_local(
                    input_video_path=in_p,
                    output_path=out_p,
                    action=act,
                    trim_start_sec=float(body.get("trim_start_sec", 0.0)),
                    trim_end_sec=float(body["trim_end_sec"]) if body.get("trim_end_sec") is not None else None,
                    speed_factor=float(body.get("speed_factor", 1.0)),
                    custom_audio_path=aud_p,
                )
                self._send_json(res)
            except Exception as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed_path == "/api/video/upload-audio":
            try:
                import base64
                import re
                from pathlib import Path

                raw_name = str(body.get("filename") or "audio.mp3")
                safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(raw_name).name) or "audio.mp3"
                data_url = str(body.get("data_url") or "")
                b64_payload = data_url.split(",", 1)[1] if "," in data_url else data_url
                raw_bytes = base64.b64decode(b64_payload)
                repo_root = Path(__file__).resolve().parent.parent
                uploads_dir = repo_root / "uploads"
                uploads_dir.mkdir(parents=True, exist_ok=True)
                dest_p = uploads_dir / safe_name
                dest_p.write_bytes(raw_bytes)
                self._send_json(
                    {
                        "saved_path": f"uploads/{safe_name}",
                        "absolute_path": str(dest_p),
                        "size_bytes": len(raw_bytes),
                    }
                )
            except Exception as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed_path == "/api/photonqc/upload-local-image":
            try:
                import base64
                import re
                from pathlib import Path

                raw_name = str(body.get("filename") or "uploaded_image.png")
                safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(raw_name).name)
                if not safe_name:
                    safe_name = "uploaded_image.png"
                data_url = str(body.get("data_url") or "")
                if "," in data_url:
                    _, b64_payload = data_url.split(",", 1)
                else:
                    b64_payload = data_url
                raw_bytes = base64.b64decode(b64_payload)
                repo_root = Path(__file__).resolve().parent.parent
                uploads_dir = repo_root / "uploads"
                uploads_dir.mkdir(parents=True, exist_ok=True)
                dest_p = uploads_dir / safe_name
                dest_p.write_bytes(raw_bytes)
                img_w, img_h = None, None
                try:
                    from PIL import Image

                    with Image.open(dest_p) as u_im:
                        img_w, img_h = u_im.size
                except Exception:
                    pass
                self._send_json(
                    {
                        "saved_path": f"uploads/{safe_name}",
                        "absolute_path": str(dest_p),
                        "stem": dest_p.stem,
                        "size_bytes": len(raw_bytes),
                        "width": img_w,
                        "height": img_h,
                    }
                )
            except Exception as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed_path == "/api/photonqc/export":
            input_path_str = body.get("input_path") or body.get("input")
            output_path_str = body.get("output_path") or body.get("output")
            if not input_path_str or not output_path_str:
                self._send_json({"error": "Missing required 'input_path' or 'output_path'"}, status=HTTPStatus.BAD_REQUEST)
                return
            try:
                from decimal import Decimal
                from pathlib import Path
                from PIL import Image
                from photonqc.backends import render_with_provenance
                from photonqc.calibration import (
                    apply_output_sharpening,
                    load_print_profile,
                    soft_proof_icc,
                    viewing_distance_for_print,
                )
                from photonqc.export import save_png_verified
                from photonqc.report import verify_and_report
                from photonqc.sizing import check_aspect_ratio, resolve_target_dimensions, validate_input_security

                in_p = self._resolve_studio_path(input_path_str)
                out_p = self._resolve_studio_path(output_path_str)
                validate_input_security(in_p)

                profile_name = body.get("profile")
                prof_data = load_print_profile(profile_name) if profile_name and profile_name != "none" else None
                raw_ppi = int(body.get("ppi", 300))
                ppi = int(prof_data.get("ppi", raw_ppi)) if (prof_data and raw_ppi == 300) else raw_ppi

                w_in = Decimal(str(body["width_in"])) if body.get("width_in") is not None else None
                h_in = Decimal(str(body["height_in"])) if body.get("height_in") is not None else None
                w_px = int(body["width_px"]) if body.get("width_px") is not None else None
                h_px = int(body["height_px"]) if body.get("height_px") is not None else None

                requested = resolve_target_dimensions(
                    width_in=w_in,
                    height_in=h_in,
                    ppi=ppi,
                    width_px=w_px,
                    height_px=h_px,
                )
                crop_policy = str(body.get("crop_policy", "reject"))
                with Image.open(in_p) as src:
                    if crop_policy == "reject":
                        check_aspect_ratio(src.size, requested)
                    if src.mode != "RGB":
                        raise ValueError("MVP expects RGB input")
                    icc = src.info.get("icc_profile")

                backend = str(body.get("backend", "lanczos"))
                repo_root = Path(__file__).resolve().parent.parent
                default_weights = repo_root / "external" / "Real-ESRGAN" / "weights" / "RealESRGAN_x4plus.pth"
                weights_arg = Path(body["weights"]).expanduser().resolve() if body.get("weights") else (
                    default_weights if (backend != "lanczos" and default_weights.is_file()) else None
                )
                repo_arg = Path(body["realesrgan_repo"]).expanduser().resolve() if body.get("realesrgan_repo") else None
                effective_backend = backend
                if backend in ("realesrgan_antidrift", "realesrgan_native") and weights_arg is None:
                    effective_backend = "lanczos"

                image, prov = render_with_provenance(
                    in_p,
                    requested,
                    effective_backend,
                    repo=repo_arg,
                    weights=weights_arg,
                    model_name=str(body.get("model_name", "RealESRGAN_x4plus")),
                    crop_policy=crop_policy,
                    tile_size=int(body.get("tile_size", 0)),
                )

                cal_info = None
                output_sharpen = bool(body.get("output_sharpen", False))
                dest_icc = Path(body["destination_icc"]).expanduser().resolve() if body.get("destination_icc") else None
                if output_sharpen or prof_data or dest_icc:
                    phys_w = float(w_in) if w_in is not None else requested[0] / float(ppi)
                    phys_h = float(h_in) if h_in is not None else requested[1] / float(ppi)
                    v_dist = viewing_distance_for_print(phys_w, phys_h)
                    med = prof_data.get("medium", profile_name or "matte") if prof_data else (profile_name or "matte")
                    if output_sharpen:
                        image, sh_meta = apply_output_sharpening(image, medium=str(med), viewing_distance_in=v_dist)
                    else:
                        sh_meta = {"applied": False}
                    proof_meta = soft_proof_icc(image, dest_icc, source_icc_bytes=icc)
                    cal_info = {
                        "profile": prof_data or profile_name,
                        "viewing_distance_in": v_dist,
                        "output_sharpening": sh_meta,
                        "soft_proof": proof_meta,
                    }

                min_mib = float(body.get("min_mib", 0.0))
                max_mib = float(body["max_mib"]) if body.get("max_mib") is not None else None
                level, _ = save_png_verified(image, out_p, ppi, min_mib, max_mib, icc)
                report_dir = Path(body.get("report_dir", out_p.parent / "photonqc_report")).expanduser().resolve()
                report = verify_and_report(
                    in_p,
                    out_p,
                    requested,
                    ppi,
                    min_mib,
                    prov.backend_label,
                    level,
                    report_dir,
                    maximum_mib=max_mib,
                    provenance=prov.to_dict(),
                    calibration_info=cal_info,
                )
                self._send_json(report)
            except Exception as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed_path == "/api/photonqc/restore":
            input_path_str = body.get("input_path") or body.get("input")
            output_path_str = body.get("output_path") or body.get("output")
            if not input_path_str or not output_path_str:
                self._send_json({"error": "Missing required 'input_path' or 'output_path'"}, status=HTTPStatus.BAD_REQUEST)
                return
            try:
                from decimal import Decimal
                from pathlib import Path
                from photonqc.restoration import SourcePreservingRestorer, restore_source_locked
                from photonqc.sizing import resolve_target_dimensions

                in_p = self._resolve_studio_path(input_path_str)
                out_p = self._resolve_studio_path(output_path_str)
                ppi = int(body.get("ppi", 300))
                w_in = Decimal(str(body["width_in"])) if body.get("width_in") is not None else None
                h_in = Decimal(str(body["height_in"])) if body.get("height_in") is not None else None
                w_px = int(body["width_px"]) if body.get("width_px") is not None else None
                h_px = int(body["height_px"]) if body.get("height_px") is not None else None
                target_size = resolve_target_dimensions(
                    width_in=w_in, height_in=h_in, ppi=ppi, width_px=w_px, height_px=h_px
                )

                backend = str(body.get("backend", "lanczos"))
                repo_root = Path(__file__).resolve().parent.parent
                default_weights = repo_root / "external" / "Real-ESRGAN" / "weights" / "RealESRGAN_x4plus.pth"
                weights_arg = Path(body["weights"]).expanduser().resolve() if body.get("weights") else (
                    default_weights if (backend != "lanczos" and default_weights.is_file()) else None
                )
                effective_backend = backend
                if backend in ("realesrgan_antidrift", "realesrgan_native") and weights_arg is None:
                    effective_backend = "lanczos"

                restorer = SourcePreservingRestorer(
                    deblock_strength=float(body.get("deblock_strength", 0.28)),
                    protect_smooth_gradients=bool(body.get("protect_smooth_gradients", True)),
                    protect_flat_black=bool(body.get("protect_flat_black", True)),
                    unsharp_radius=float(body.get("unsharp_radius", 1.6)),
                    unsharp_percent=int(body.get("unsharp_percent", 75)),
                    unsharp_threshold=int(body.get("unsharp_threshold", 2)),
                    use_laplacian_pyramid=bool(body.get("use_laplacian_pyramid", False)),
                )
                report_dir = Path(body.get("report_dir", out_p.parent / "photonqc_restore_report")).expanduser().resolve()
                rep = restore_source_locked(
                    input_path=in_p,
                    output_path=out_p,
                    target_size=target_size,
                    ppi=ppi,
                    minimum_mib=float(body.get("min_mib", 0.0)),
                    maximum_mib=float(body["max_mib"]) if body.get("max_mib") is not None else None,
                    backend=effective_backend,
                    weights=weights_arg,
                    restorer=restorer,
                    report_dir=report_dir,
                )
                self._send_json(rep)
            except Exception as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed_path == "/api/photonqc/evaluate":
            cand_str = body.get("candidate_path") or body.get("candidate")
            if not cand_str:
                self._send_json({"error": "Missing required 'candidate_path'"}, status=HTTPStatus.BAD_REQUEST)
                return
            try:
                from pathlib import Path
                from PIL import Image
                from photonqc.evaluation import (
                    evaluate_flat_black_background,
                    evaluate_heart_gold_case,
                    evaluate_laplacian_frequency_spectrum,
                    evaluate_pair,
                )

                cand_p = self._resolve_studio_path(cand_str)
                ref_str = body.get("reference_path") or body.get("reference")
                ref_p = self._resolve_studio_path(ref_str) if ref_str else None
                metrics = evaluate_pair(ref_p, cand_p)
                with Image.open(cand_p) as cand_im:
                    cand_im.load()
                    if bool(body.get("check_heart", False)):
                        metrics["heart_gold_case"] = evaluate_heart_gold_case(cand_im)
                    if bool(body.get("check_flat_black", False)):
                        metrics["flat_black_background"] = evaluate_flat_black_background(cand_im)
                    if bool(body.get("check_pyramids", False)):
                        ref_im = None
                        if ref_p and ref_p.is_file():
                            with Image.open(ref_p) as r_im:
                                r_im.load()
                                ref_im = r_im.copy()
                        metrics["laplacian_pyramid_spectrum"] = evaluate_laplacian_frequency_spectrum(
                            cand_im, reference=ref_im
                        )
                self._send_json(metrics)
            except Exception as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed_path == "/api/photonqc/inspect":
            input_str = body.get("input_path") or body.get("input")
            if not input_str:
                self._send_json({"error": "Missing required 'input_path'"}, status=HTTPStatus.BAD_REQUEST)
                return
            try:
                from pathlib import Path
                from PIL import Image
                from photonqc.calibration import inspect_icc_profile
                from photonqc.report import sha256
                from photonqc.sizing import validate_input_security

                in_p = self._resolve_studio_path(input_str)
                validate_input_security(in_p)
                with Image.open(in_p) as im:
                    im.load()
                    w, h = im.size
                    mode = im.mode
                    fmt = im.format
                    dpi = im.info.get("dpi")
                    icc_info = inspect_icc_profile(im.info.get("icc_profile"))
                mib = in_p.stat().st_size / (1024 * 1024)
                self._send_json(
                    {
                        "path": str(in_p),
                        "width": w,
                        "height": h,
                        "mode": mode,
                        "format": fmt,
                        "dpi": list(dpi) if dpi else None,
                        "size_bytes": in_p.stat().st_size,
                        "size_mib": round(mib, 6),
                        "sha256": sha256(in_p),
                        "icc": icc_info,
                    }
                )
            except Exception as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed_path == "/api/photonqc/calibrate":
            input_str = body.get("input_path") or body.get("input")
            if not input_str:
                self._send_json({"error": "Missing required 'input_path'"}, status=HTTPStatus.BAD_REQUEST)
                return
            try:
                from pathlib import Path
                from PIL import Image
                from photonqc.calibration import (
                    apply_output_sharpening,
                    evaluate_series_cohesion,
                    load_print_profile,
                    soft_proof_icc,
                    viewing_distance_for_print,
                )
                from photonqc.sizing import validate_input_security

                in_p = self._resolve_studio_path(input_str)
                validate_input_security(in_p)
                prof_name = str(body.get("profile", "matte_300ppi"))
                prof_data = load_print_profile(prof_name)
                w_in = float(body.get("width_in", 16.0))
                h_in = float(body.get("height_in", 24.0))
                v_dist = viewing_distance_for_print(w_in, h_in)
                dest_icc_str = body.get("destination_icc")
                dest_icc = Path(dest_icc_str).expanduser().resolve() if dest_icc_str else None

                with Image.open(in_p) as im:
                    im.load()
                    icc = im.info.get("icc_profile")
                    proof = soft_proof_icc(im, dest_icc, source_icc_bytes=icc)
                    _, sh_meta = apply_output_sharpening(
                        im,
                        medium=str(prof_data.get("medium", prof_name)),
                        viewing_distance_in=v_dist,
                    )

                res_data: dict[str, Any] = {
                    "input": str(in_p),
                    "profile": prof_data,
                    "viewing_distance_in": v_dist,
                    "output_sharpening": sh_meta,
                    "soft_proof": proof,
                }
                series_raw = body.get("series_paths") or body.get("series") or []
                if series_raw:
                    series_list = [Path(p).expanduser().resolve() for p in series_raw]
                    cohesion = evaluate_series_cohesion(in_p, series_list)
                    res_data["series_cohesion"] = cohesion.to_dict()
                self._send_json(res_data)
            except Exception as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed_path == "/api/photonqc/benchmark":
            gt_str = body.get("ground_truth_path") or body.get("ground_truth")
            if not gt_str:
                self._send_json({"error": "Missing required 'ground_truth_path'"}, status=HTTPStatus.BAD_REQUEST)
                return
            try:
                from pathlib import Path
                from photonqc.benchmark import DegradationSpec, run_benchmark

                gt_p = self._resolve_studio_path(gt_str)
                out_dir = self._resolve_studio_path(body.get("output_dir", "outputs/benchmark"))
                deg = DegradationSpec(
                    scale_factor=int(body.get("scale_factor", 4)),
                    gaussian_blur_sigma=float(body.get("gaussian_blur_sigma", 1.0)),
                    noise_sigma=float(body.get("noise_sigma", 1.5)),
                )
                repo_root = Path(__file__).resolve().parent.parent
                default_weights = repo_root / "external" / "Real-ESRGAN" / "weights" / "RealESRGAN_x4plus.pth"
                weights_arg = Path(body["weights"]).expanduser().resolve() if body.get("weights") else (
                    default_weights if default_weights.is_file() else None
                )
                summary = run_benchmark(
                    ground_truth_path=gt_p,
                    output_dir=out_dir,
                    degradation=deg,
                    weights_path=weights_arg,
                )
                self._send_json(summary)
            except Exception as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed_path == "/api/photonqc/frequency-separate":
            input_str = body.get("input_path") or body.get("input")
            output_str = body.get("output_path") or body.get("output")
            if not input_str or not output_str:
                self._send_json(
                    {"error": "Missing required 'input_path' or 'output_path'"},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            try:
                from pathlib import Path
                from PIL import Image
                from photonqc.pyramids import LaplacianPyramidConfig, frequency_separate_portrait_lighting
                from photonqc.report import sha256
                from photonqc.sizing import validate_input_security

                in_p = self._resolve_studio_path(input_str)
                out_p = self._resolve_studio_path(output_str)
                validate_input_security(in_p)

                with Image.open(in_p) as im:
                    im.load()
                    rgb_in = im.convert("RGB")

                cfg = LaplacianPyramidConfig(
                    levels=int(body.get("levels", 5)),
                    scale_factor=int(body.get("scale_factor", 1)),
                    use_neural_sr=bool(body.get("use_neural_sr", False)),
                    lighting_smooth_blend=float(body.get("lighting_smooth_blend", 0.16)),
                    pore_band_gain=float(body.get("pore_band_gain", 1.08)),
                    meso_band_gain=float(body.get("meso_band_gain", 1.10)),
                    skin_retouch=float(body.get("skin_retouch", 0.45)),
                    capture_sharpen=float(body.get("capture_sharpen", 0.65)),
                )
                out_img, meta = frequency_separate_portrait_lighting(rgb_in, config=cfg)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_img.save(out_p, format="PNG")
                meta["output_path"] = str(out_p)
                meta["output_sha256"] = sha256(out_p)
                self._send_json(meta)
            except Exception as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed_path == "/api/photonqc/pyramid-blend":
            img_a_str = body.get("image_a") or body.get("input_path")
            out_str = body.get("output_path") or body.get("output")
            if not img_a_str or not out_str:
                self._send_json(
                    {"error": "Missing required 'image_a' or 'output_path'"},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            try:
                import numpy as np
                from pathlib import Path
                from PIL import Image
                from photonqc.pyramids import laplacian_pyramid_blend
                from photonqc.report import sha256
                from photonqc.sizing import validate_input_security

                in_a = self._resolve_studio_path(img_a_str)
                img_b_str = body.get("image_b") or img_a_str
                in_b = self._resolve_studio_path(img_b_str)
                out_p = self._resolve_studio_path(out_str)
                validate_input_security(in_a)
                validate_input_security(in_b)

                with Image.open(in_a) as im_a, Image.open(in_b) as im_b:
                    im_a.load()
                    im_b.load()
                    rgb_a = im_a.convert("RGB")
                    rgb_b = im_b.convert("RGB")
                    if rgb_b.size != rgb_a.size:
                        rgb_b = rgb_b.resize(rgb_a.size, Image.Resampling.LANCZOS)

                mask_str = body.get("mask_path") or body.get("mask")
                if mask_str:
                    m_p = Path(mask_str).expanduser().resolve()
                    validate_input_security(m_p)
                    with Image.open(m_p) as m_im:
                        m_im.load()
                        mask_in: Any = m_im.copy()
                else:
                    w, h = rgb_a.size
                    m_arr = np.zeros((h, w), dtype=np.float64)
                    m_arr[:, : w // 2] = 1.0
                    mask_in = m_arr

                levels = int(body.get("levels", 5))
                blended, meta = laplacian_pyramid_blend(rgb_a, rgb_b, mask_in, levels=levels)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                blended.save(out_p, format="PNG")
                meta["output_path"] = str(out_p)
                meta["output_sha256"] = sha256(out_p)
                self._send_json(meta)
            except Exception as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed_path == "/api/sequential-recon-4x":
            input_path = body.get("input_path") or body.get("image_path")
            if not input_path:
                self._send_json({"error": "Missing required field 'input_path'"}, status=HTTPStatus.BAD_REQUEST)
                return

            try:
                from .restoration import PILLOW_AVAILABLE, execute_sequential_reconstruction_workflow
            except ImportError:
                self._send_json({"error": "Restoration module could not be imported."}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            if not PILLOW_AVAILABLE:
                self._send_json({"error": "Pillow is not installed."}, status=HTTPStatus.BAD_REQUEST)
                return

            try:
                output_path = body.get("output_path") or None
                processing_path = body.get("processing_path", "path_b_generative")

                rep, rep_dict = execute_sequential_reconstruction_workflow(
                    input_path=input_path,
                    output_path=output_path,
                    processing_path=processing_path,
                    generate_report=True,
                )
                self._send_json(rep_dict)
            except Exception as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if parsed_path == "/api/png-lock-upscale":
            input_path = body.get("input_path") or body.get("image_path")
            if not input_path:
                self._send_json({"error": "Missing required field 'input_path'"}, status=HTTPStatus.BAD_REQUEST)
                return

            try:
                from .restoration import PILLOW_AVAILABLE, execute_4x_full_color_png_upscale
            except ImportError:
                self._send_json({"error": "Restoration module could not be imported."}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            if not PILLOW_AVAILABLE:
                self._send_json({"error": "Pillow is not installed."}, status=HTTPStatus.BAD_REQUEST)
                return

            try:
                output_path = body.get("output_path") or None
                unsharp_radius = float(body.get("unsharp_radius", 1.1))
                unsharp_percent = int(body.get("unsharp_percent", 85))
                unsharp_threshold = int(body.get("unsharp_threshold", 3))
                compress_level = int(body.get("compress_level", 0))
                min_mb = float(body.get("min_mb", 12.0))

                rep, rep_dict = execute_4x_full_color_png_upscale(
                    input_path=input_path,
                    output_path=output_path,
                    unsharp_radius=unsharp_radius,
                    unsharp_percent=unsharp_percent,
                    unsharp_threshold=unsharp_threshold,
                    compress_level=compress_level,
                    min_mb=min_mb,
                    generate_report=True,
                )
                self._send_json(rep_dict)
            except Exception as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if parsed_path == "/api/recon-4x":
            input_path = body.get("input_path") or body.get("image_path")
            if not input_path:
                self._send_json({"error": "Missing required field 'input_path'"}, status=HTTPStatus.BAD_REQUEST)
                return

            try:
                from .restoration import PILLOW_AVAILABLE, execute_4x_reconstruction_lock
            except ImportError:
                self._send_json({"error": "Restoration module could not be imported."}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            if not PILLOW_AVAILABLE:
                self._send_json({"error": "Pillow is not installed."}, status=HTTPStatus.BAD_REQUEST)
                return

            try:
                output_path = body.get("output_path") or None
                backend = body.get("backend", "realesrnet_x4plus")
                denoise_strength = float(body.get("denoise_strength", 0.15))
                blend_ratio = float(body.get("blend_ratio", 0.20))
                protect_sky_haze = bool(body.get("protect_sky_haze", True))
                output_format = body.get("output_format")

                rep, rep_dict = execute_4x_reconstruction_lock(
                    input_path=input_path,
                    output_path=output_path,
                    backend=backend,
                    denoise_strength=denoise_strength,
                    blend_ratio=blend_ratio,
                    protect_sky_haze=protect_sky_haze,
                    output_format=output_format,
                    generate_report=True,
                    use_neural_sr=bool(body.get("use_neural_sr", True)),
                )
                self._send_json({
                    "success": rep.validation_passed,
                    "report": rep_dict,
                    **rep_dict,
                })
            except Exception as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if parsed_path == "/api/export-closed-loop":
            input_path = body.get("input_path") or body.get("image_path")
            if not input_path:
                self._send_json({"error": "Missing required field 'input_path'"}, status=HTTPStatus.BAD_REQUEST)
                return

            try:
                from .restoration import PILLOW_AVAILABLE, export_closed_loop
            except ImportError:
                self._send_json({"error": "Restoration module could not be imported."}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            if not PILLOW_AVAILABLE:
                self._send_json({"error": "Pillow is not installed."}, status=HTTPStatus.BAD_REQUEST)
                return

            try:
                output_path = body.get("output_path") or "export_output.png"
                run_rep, rep_dict = export_closed_loop(
                    input_path=input_path,
                    output_path=output_path,
                    target_width=body.get("target_width"),
                    target_height=body.get("target_height"),
                    width_in=body.get("width_in"),
                    height_in=body.get("height_in"),
                    ppi=int(body.get("ppi", 300)),
                    min_mb=float(body.get("min_mb")) if body.get("min_mb") is not None else None,
                    output_format=body.get("output_format"),
                    add_noise=bool(body.get("add_noise", False)),
                    generate_report=True,
                )
                self._send_json(rep_dict)
            except Exception as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if parsed_path == "/api/upscale-102mp":
            input_path = body.get("input_path") or body.get("image_path")
            if not input_path:
                self._send_json({"error": "Missing required field 'input_path'"}, status=HTTPStatus.BAD_REQUEST)
                return

            try:
                from .restoration import PILLOW_AVAILABLE, RestorationConfig, restore_and_upscale_102mp
            except ImportError:
                self._send_json({"error": "Restoration module could not be imported."}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            if not PILLOW_AVAILABLE:
                self._send_json({
                    "error": "Pillow is not installed. Run: pip install Pillow (or pip install 'optical-camera-compiler[upscale]')"
                }, status=HTTPStatus.BAD_REQUEST)
                return

            try:
                config = RestorationConfig(
                    cleanup_enabled=bool(body.get("cleanup", True)),
                    sharpening_enabled=bool(body.get("sharpening", True)),
                    human_skin_realism=bool(body.get("human_skin_realism", True)),
                )
                output_path = body.get("output_path") or None
                output_format = body.get("output_format") or None
                report = restore_and_upscale_102mp(
                    input_path=input_path,
                    output_path=output_path,
                    config=config,
                    output_format=output_format,
                )
                self._send_json(report)
            except Exception as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if parsed_path == "/api/recommend-rigs":
            prompt = body.get("prompt", "")
            target = body.get("target", "flux")
            num_recommendations = int(body.get("num_recommendations", 3))
            try:
                from .intelligence import PromptIntelligenceEngine
                recs = PromptIntelligenceEngine.recommend_rigs(
                    prompt=prompt,
                    target=target,
                    num_recommendations=num_recommendations,
                )
                self._send_json({
                    "prompt": prompt,
                    "target": target,
                    "recommendations": [r.to_dict() for r in recs],
                })
            except Exception as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if parsed_path == "/api/vision/analyze":
            from pathlib import Path
            from .vision_advisor import analyze_reference_image

            image_path = body.get("image_path")
            data_url = body.get("data_url")
            if not image_path and not data_url:
                self._send_json({"error": "Attach a reference image first ('image_path' or 'data_url' required)."}, status=HTTPStatus.BAD_REQUEST)
                return
            try:
                repo_root = Path(__file__).resolve().parent.parent
                result = analyze_reference_image(
                    image_path=image_path,
                    data_url=data_url,
                    user_goal=str(body.get("user_goal") or ""),
                    model=body.get("model"),
                    target=str(body.get("target") or "flux"),
                    lean_mode=bool(body.get("lean_mode", False)),
                    num_recommendations=int(body.get("num_recommendations", 3)),
                    repo_root=repo_root,
                )
                self._send_json(result)
            except FileNotFoundError as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)
            except ValueError as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)
            except Exception as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.SERVICE_UNAVAILABLE)
            return

        # /api/compile
        scene_text = body.get("scene") or body.get("subject") or ""
        target_engine = body.get("target", "flux")
        profile_name = body.get("profile", "phase_one_iq4")

        try:
            compiler = self.get_compiler(profile_name)
            payload = compiler.compile(
                scene=scene_text,
                target=target_engine,
                framing=body.get("framing"),
                environment=body.get("environment"),
                wardrobe=body.get("wardrobe"),
                mood=body.get("mood"),
                aperture=body.get("aperture"),
                lens=body.get("lens"),
                lighting=body.get("lighting"),
                aspect_ratio=body.get("aspect_ratio", "4:5"),
                film_stock=body.get("film_stock"),
                optical_filter=body.get("optical_filter"),
                shutter_speed=body.get("shutter_speed"),
                lighting_modifier=body.get("lighting_modifier"),
                custom_positives=body.get("custom_positives"),
                custom_negatives=body.get("custom_negatives"),
                reference=body.get("reference"),
                sharpness_protocol=body.get("sharpness_protocol", True),
                output_resolution=body.get("output_resolution"),
                suppress_text_branding=body.get("suppress_text_branding", True),
                human_skin_realism=body.get("human_skin_realism", True),
                content_type=body.get("content_type", "photograph"),
                text_preservation=body.get("text_preservation", True),
                camera_angle=body.get("camera_angle"),
                color_mode=body.get("color_mode"),
                crowd_action=body.get("crowd_action"),
                capture_mode=body.get("capture_mode"),
                lighting_preset=body.get("lighting_preset"),
                product_crop=body.get("product_crop"),
                sku_color=body.get("sku_color"),
                cap_geometry=body.get("cap_geometry"),
                label_kerning=body.get("label_kerning"),
                material_finish=body.get("material_finish"),
                seam_geometry=body.get("seam_geometry"),
                approval_gate_100pct=body.get("approval_gate_100pct", True),
                hand_lock=body.get("hand_lock", False),
                grip_type=body.get("grip_type"),
                hand_details=body.get("hand_details"),
                anamorphic=body.get("anamorphic", False),
                anamorphic_squeeze=body.get("anamorphic_squeeze") or body.get("squeeze"),
                streak_flare=body.get("streak_flare"),
                iris_blades=body.get("iris_blades"),
                gobo=body.get("gobo"),
                grip_modifier=body.get("grip_modifier") or body.get("grip"),
                lighting_ratio=body.get("lighting_ratio"),
                copy_space=body.get("copy_space"),
                ad_safe_zone=body.get("ad_safe_zone"),
                body_volume=body.get("body_volume"),
                weight_lb=body.get("weight_lb"),
                material_style=body.get("material_style") or body.get("material"),
                background_style=body.get("background_style"),
                is_4d_volumetric=bool(body.get("is_4d_volumetric") or body.get("volumetric_4d", False)),
                remove_text_when_present=bool(body.get("remove_text_when_present") or body.get("remove_text", False)),
                paper_profile=body.get("paper_profile") or body.get("paper"),
                policy_safe=bool(body.get("policy_safe", False)),
                stress_probe=body.get("stress_probe") or body.get("probe"),
                min_mb=body.get("min_mb"),
                cct_kelvin=body.get("cct_kelvin") or body.get("cct"),
                illuminance_lux=body.get("illuminance_lux") or body.get("lux"),
                spectral_cri=body.get("spectral_cri") or body.get("cri"),
                wall_surround=body.get("wall_surround"),
                gallery_zone=body.get("gallery_zone"),
                anchor_image_id=body.get("anchor_image_id") or body.get("anchor_id"),
                reconstruction_lock=body.get("reconstruction_lock") or body.get("recon_4x", False),
                sr_backend=body.get("sr_backend"),
                sr_denoise=float(body["sr_denoise"]) if body.get("sr_denoise") is not None else None,
                sr_blend=float(body["sr_blend"]) if body.get("sr_blend") is not None else None,
                protect_sky_haze=bool(body.get("protect_sky_haze", True)),
                png_lock=body.get("png_lock") or body.get("png_output_lock", False),
                png_min_mb=float(body["png_min_mb"]) if body.get("png_min_mb") is not None else None,
                depixelate_v2=body.get("depixelate_v2") or body.get("depix_v2", False),
                depix_camera=body.get("depix_camera"),
                depix_lens=body.get("depix_lens"),
                skin_lighting=body.get("skin_lighting") or body.get("skin_lighting_modifier"),
                sequential_recon_orchestrator=body.get("sequential_recon_orchestrator") or body.get("sequential_recon_4x", False),
                processing_path=body.get("processing_path"),
                lean_mode=bool(body.get("lean_mode", False)),
            )
            self._send_json(payload.to_dict())
        except Exception as err:
            self._send_json({"error": str(err)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)


def run_server(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = False) -> None:
    """Start local web studio server, or open existing instance cleanly if already live on `port`."""
    import errno
    from pathlib import Path
    import urllib.request

    repo_root = Path(__file__).resolve().parent.parent
    os.chdir(str(repo_root))
    server_address = (host, port)
    url = f"http://{host}:{port}"
    ThreadingHTTPServer.allow_reuse_address = True
    try:
        httpd = ThreadingHTTPServer(server_address, StudioAPIHandler)
    except OSError as err:
        if err.errno == errno.EADDRINUSE:
            try:
                with urllib.request.urlopen(f"{url}/api/health", timeout=1.5) as resp:
                    if resp.status == 200 and "ok" in resp.read().decode("utf-8", errors="ignore"):
                        sys.stdout.write(f"Optical Studio server is already running cleanly at {url}\n")
                        sys.stdout.flush()
                        if open_browser:
                            webbrowser.open(url)
                        return
            except Exception:
                pass
        raise

    sys.stdout.write("=" * 75 + "\n")
    sys.stdout.write("  OPTICAL CAMERA COMPILER // MASTER STUDIO CONSOLE v2.1\n")
    sys.stdout.write(f"  Live at: {url}\n")
    sys.stdout.write(f"  Available Hardware Profiles: {len(list_available_profiles())} Elite Camera Systems\n")
    sys.stdout.write("  PhotonQC Engineering Lab: Neural SR (MPS/RRDBNet) • Print ICC • Gold-Case QC • Benchmark\n")
    sys.stdout.write("  REST API: /api/compile, /api/profiles, /api/photonqc/[status|export|restore|evaluate|inspect|calibrate|benchmark]\n")
    sys.stdout.write("  Press Ctrl+C to stop.\n")
    sys.stdout.write("=" * 75 + "\n")
    sys.stdout.flush()

    if open_browser:
        webbrowser.open(url)

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        sys.stdout.write("\nStudio server stopped.\n")
    finally:
        httpd.server_close()


def main() -> None:
    """CLI runner for web studio. Automatically uses local .venv/bin/python if invoked via system python3."""
    from pathlib import Path

    repo_venv_py = Path(__file__).resolve().parent.parent / ".venv" / "bin" / "python"
    if (
        sys.prefix == sys.base_prefix
        and repo_venv_py.is_file()
        and os.environ.get("OPTICAL_STUDIO_VENV_BOOTSTRAPPED") != "1"
    ):
        env = {**os.environ, "OPTICAL_STUDIO_VENV_BOOTSTRAPPED": "1"}
        os.execve(str(repo_venv_py), [str(repo_venv_py), "-m", "optical_compiler.web", *sys.argv[1:]], env)

    parser = argparse.ArgumentParser(description="Run Optical Camera Compiler Studio Web UI")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface (default: 127.0.0.1)")
    parser.add_argument("--port", "-p", type=int, default=8765, help="Port number (default: 8765)")
    parser.add_argument("--open", "-o", action="store_true", help="Automatically open default web browser")
    args = parser.parse_args()

    run_server(host=args.host, port=args.port, open_browser=args.open)


if __name__ == "__main__":
    main()
