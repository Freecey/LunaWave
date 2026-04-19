"""
LunaWave CLI — Rich-formatted command interface 💜
"""

import click
import rich.console
import rich.panel
import rich.table
from rich.progress import Progress, track
from pathlib import Path
import sys

from .spectrogram import generate_spectrogram
from .waveform import generate_waveform
from .audio_features import extract_features, print_features
from .visualizer import LunaStyle


console = rich.console.Console()


@click.group()
@click.version_option(version="1.0.0")
def cli():
    """
    🌊 LunaWave — Audio Visualization by Luna 💜
    
    Visualize your sound with beautiful spectrograms and waveforms.
    """
    LunaStyle.set_global_style()


@cli.command()
@click.argument('audio_path', type=click.Path(exists=True))
@click.option('-o', '--output', 'output_path', type=click.Path(), help='Output image path')
@click.option('--n-fft', default=2048, help='FFT window size')
@click.option('--hop-length', default=512, help='Hop length')
@click.option('--n-mels', default=128, help='Number of mel bands')
@click.option('--cmap', default='magma', help='Colormap')
def spectrogram(audio_path, output_path, n_fft, hop_length, n_mels, cmap):
    """Generate a spectrogram visualization 🎨"""
    
    console.print(f"\n🌊 [bold purple]Generating spectrogram...[/bold purple]")
    console.print(f"   📁 File: {audio_path}")
    
    try:
        fig = generate_spectrogram(
            audio_path, 
            output_path=output_path,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            cmap=cmap
        )
        
        if not output_path:
            console.print("[green]✅[/green] Spectrogram generated successfully!")
        else:
            console.print(f"[green]✅[/green] Saved to {output_path}")
            
    except Exception as e:
        console.print(f"[red]❌ Error:[/red] {str(e)}")
        sys.exit(1)


@cli.command()
@click.argument('audio_path', type=click.Path(exists=True))
@click.option('-o', '--output', 'output_path', type=click.Path(), help='Output image path')
@click.option('--show-rms/--no-rms', default=True, help='Show RMS envelope')
def waveform(audio_path, output_path, show_rms):
    """Generate a waveform visualization 📊"""
    
    console.print(f"\n🎵 [bold purple]Generating waveform...[/bold purple]")
    console.print(f"   📁 File: {audio_path}")
    
    try:
        fig = generate_waveform(
            audio_path,
            output_path=output_path,
            show_rms=show_rms
        )
        
        if not output_path:
            console.print("[green]✅[/green] Waveform generated successfully!")
        else:
            console.print(f"[green]✅[/green] Saved to {output_path}")
            
    except Exception as e:
        console.print(f"[red]❌ Error:[/red] {str(e)}")
        sys.exit(1)


@cli.command()
@click.argument('audio_path', type=click.Path(exists=True))
@click.option('--json', 'json_output', is_flag=True, help='Output as JSON')
def features(audio_path, json_output):
    """Extract and display audio features 🎧"""
    
    console.print(f"\n🎧 [bold purple]Analyzing audio...[/bold purple]")
    console.print(f"   📁 File: {audio_path}")
    
    try:
        feats = extract_features(audio_path)
        
        if json_output:
            import json
            console.print(json.dumps(feats, indent=2))
        else:
            print_features(feats)
            
    except Exception as e:
        console.print(f"[red]❌ Error:[/red] {str(e)}")
        sys.exit(1)


@cli.command()
@click.argument('audio_path', type=click.Path(exists=True))
@click.argument('vis_type', type=click.Choice(['spectrogram', 'waveform', 'both']))
@click.option('-o', '--output', 'output_dir', type=click.Path(), help='Output directory')
def generate(audio_path, vis_type, output_dir):
    """Generate visualization(s) of specified type 🔮"""
    
    console.print(f"\n✨ [bold purple]Generating {vis_type}...[/bold purple]")
    
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        base_name = Path(audio_path).stem
        if vis_type == 'spectrogram':
            output_path = output_dir / f"{base_name}_spectrogram.png"
        elif vis_type == 'waveform':
            output_path = output_dir / f"{base_name}_waveform.png"
        else:
            spectro_path = output_dir / f"{base_name}_spectrogram.png"
            wave_path = output_dir / f"{base_name}_waveform.png"
            output_path = (spectro_path, wave_path)
    else:
        output_path = None
    
    try:
        if vis_type == 'spectrogram':
            generate_spectrogram(audio_path, output_path)
        elif vis_type == 'waveform':
            generate_waveform(audio_path, output_path)
        elif vis_type == 'both':
            if output_dir:
                generate_spectrogram(audio_path, spectro_path)
                generate_waveform(audio_path, wave_path)
            else:
                generate_spectrogram(audio_path)
                generate_waveform(audio_path)
        
        console.print("[green]✅[/green] Done!")
        
    except Exception as e:
        console.print(f"[red]❌ Error:[/red] {str(e)}")
        sys.exit(1)


@cli.command()
@click.argument('directory', type=click.Path(exists=True))
@click.option('--type', 'vis_type', type=click.Choice(['spectrogram', 'waveform', 'both']),
              default='both', help='Visualization type to generate')
@click.option('-o', '--output', 'output_dir', type=click.Path(), help='Output directory')
@click.option('--features/--no-features', default=False, help='Also extract features')
def batch(directory, vis_type, output_dir, features):
    """Batch process all audio files in a directory 📂"""
    
    audio_extensions = {'.mp3', '.wav', '.flac', '.ogg', '.m4a', '.aiff', '.aif'}
    
    dir_path = Path(directory)
    audio_files = [f for f in dir_path.iterdir() 
                   if f.suffix.lower() in audio_extensions]
    
    if not audio_files:
        console.print("[yellow]⚠️ No audio files found![/yellow]")
        return
    
    console.print(f"\n📂 [bold purple]Batch processing {len(audio_files)} files...[/bold purple]")
    
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
    else:
        output_path = None
    
    table = rich.table.Table(show_header=True, header_style="bold purple")
    table.add_column("File", style="white")
    table.add_column("Status", justify="center")
    
    for audio_file in track(audio_files, description="Processing..."):
        try:
            base_name = audio_file.stem
            
            if vis_type in ['spectrogram', 'both']:
                out_path = output_path / f"{base_name}_spectrogram.png" if output_path else None
                generate_spectrogram(str(audio_file), output_path=out_path)
            
            if vis_type in ['waveform', 'both']:
                out_path = output_path / f"{base_name}_waveform.png" if output_path else None
                generate_waveform(str(audio_file), output_path=out_path)
            
            if features:
                feats = extract_features(str(audio_file))
                
            table.add_row(audio_file.name, "[green]✓[/green]")
            
        except Exception as e:
            table.add_row(audio_file.name, f"[red]✗ {str(e)}[/red]")
    
    console.print(table)
    console.print(f"\n[bold purple]✨ Batch complete![/bold purple]")


if __name__ == '__main__':
    cli()
