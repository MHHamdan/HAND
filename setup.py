from setuptools import find_packages, setup

setup(name="hand",
      version="1.0.0",
      description="HAND: hierarchical handwritten document recognition on READ 2016 (reconstruction code)",
      author="Mohammed Hamdan",
      author_email="mh2022ets@gmail.com",
      url="https://github.com/MHHamdan/HAND",
      license="MIT (own code); CeCILL-C (files derived from DAN, see NOTICE.md)",
      packages=find_packages(include=["hand", "hand.*", "hand_v2", "hand_v2.*", "hand_paper_v1", "hand_paper_v1.*"]),
      python_requires=">=3.10")
