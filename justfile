# List the commands.
default:
    @just --list

# Follow your BGA table in the terminal; needs `just server`. `just cli --seek` joins a table first.
[working-directory: 'python']
cli *args:
    @uv run python -m py7wonders_ml.tracker_cli {{args}}

# Run the tracker server, which the terminal and web apps both use.
[working-directory: 'python']
server *args:
    @uv run python -m py7wonders_ml.tracker_api {{args}}
