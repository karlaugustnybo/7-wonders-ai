# List the commands.
default:
    @just --list

# Follow your BGA table in the terminal, with its own server if none runs. `just cli --seek` joins a table first.
[working-directory: 'python']
cli *args:
    @uv run python -m py7wonders_ml.tracker_cli {{args}}

# Run the tracker server on its own: for the web app, or to keep it running between games.
[working-directory: 'python']
server *args:
    @uv run python -m py7wonders_ml.tracker_api {{args}}
