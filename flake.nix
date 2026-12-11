{
  description = "Smooth GP bathymetry mapping with HoloOcean";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      python = pkgs.python3;

      # HoloOcean Python client, built from the vendored source tree.
      holoocean = python.pkgs.buildPythonPackage {
        pname = "holoocean";
        version = "2.3.0";
        pyproject = true;
        src = ./HoloOcean-release/client;
        build-system = [ python.pkgs.setuptools ];
        dependencies = with python.pkgs; [
          posix-ipc
          numpy
          scipy
          matplotlib
        ];
        doCheck = false; # tests need the Unreal simulator binary
        pythonImportsCheck = [ "holoocean" ];
      };

      # GPBoost (Vecchia GP bathymetry map); not in nixpkgs, use the PyPI wheel.
      gpboost = python.pkgs.buildPythonPackage rec {
        pname = "gpboost";
        version = "1.8.0";
        format = "wheel";
        src = pkgs.fetchurl {
          url = "https://files.pythonhosted.org/packages/py3/g/gpboost/gpboost-${version}-py3-none-manylinux_2_27_x86_64.whl";
          sha256 = "73cbf518eefc70f15ce31cb9af9aefa9ac08c0b5f29bb7ac2eff982b624fb18b";
        };
        nativeBuildInputs = [ pkgs.autoPatchelfHook ];
        buildInputs = [
          pkgs.stdenv.cc.cc.lib
          pkgs.llvmPackages.openmp
        ];
        dependencies = with python.pkgs; [
          numpy
          scipy
          pandas
          scikit-learn
          optuna
        ];
        pythonImportsCheck = [ "gpboost" ];
      };

      pythonEnv = python.withPackages (
        ps: with ps; [
          holoocean
          gpboost
          pyarrow
          filterpy
          numpy
          scipy
          pandas
          matplotlib
          scikit-learn
          joblib
          lightgbm
          torch
          gpytorch
        ]
      );
    in
    {
      packages.${system} = {
        inherit holoocean;
        default = pythonEnv;
      };

      devShells.${system}.default = pkgs.mkShell {
        packages = [ pythonEnv ];
      };

      formatter.${system} = pkgs.nixfmt-rfc-style;
    };
}
