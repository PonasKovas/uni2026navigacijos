{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
  packages = [
    (pkgs.python3.withPackages (ps: [
      ps.pyserial
      ps.numpy
      ps.matplotlib
      ps.tkinter   # Matplotlib GUI backend fallback
    ]))
  ];

  shellHook = ''
    echo "Python environment loaded (pyserial, numpy, matplotlib)."
    echo "Run: python show_raw_data.py, python calibrate_accel.py, python map_room.py"
  '';
}