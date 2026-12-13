# SPDX-License-Identifier: Apache-2.0

def matches(path, rule):
    return path.startswith(rule) if rule.endswith("/") else path == rule
