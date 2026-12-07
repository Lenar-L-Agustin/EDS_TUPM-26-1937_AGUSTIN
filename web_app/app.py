
# ==========================================
# 1. IMPORTS
# ==========================================

import os
import pandas as pd

from flask import (
    Flask,
    render_template,
    redirect,
    url_for,
    request,
    flash,
    send_from_directory
)

from flask_login import (
    LoginManager,
    login_user,
    login_required,
    logout_user,
    current_user
)

from flask_wtf.csrf import CSRFProtect

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from urllib.parse import urlsplit

from forms import RegisterForm, LoginForm
from models import db, User, Student


# ==========================================
# 2. APPLICATION CONFIGURATION
# ==========================================

app = Flask(__name__, instance_relative_config=True)

app.config['SECRET_KEY'] = os.environ.get(
    'SECRET_KEY',
    'lidar-insight-development-key-change-before-deployment'
)

app.config['SQLALCHEMY_DATABASE_URI'] = (
    'sqlite:///' + os.path.join(app.instance_path, 'app.db')
)

app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False


# ==========================================
# 3. CSRF PROTECTION
# ==========================================

csrf = CSRFProtect(app)


# ==========================================
# 4. DATABASE INITIALIZATION
# ==========================================

db.init_app(app)


# ==========================================
# 5. LOGIN MANAGER
# ==========================================

login_manager = LoginManager()

login_manager.init_app(app)

login_manager.login_view = 'login'

login_manager.login_message = 'Please sign in to access this page.'

login_manager.login_message_category = 'warning'


@login_manager.user_loader
def load_user(user_id):

    try:
        return db.session.get(User, int(user_id))

    except (ValueError, TypeError):
        return None


# ==========================================
# 6. ANALYSIS RESULTS DIRECTORY
# ==========================================

RESULTS_FOLDER = os.path.abspath(
    os.path.join(
        app.root_path,
        '..',
        'analysis_results'
    )
)


ALLOWED_ANALYSIS_FILES = {
    'range_intensity.png',
    'range_groups.png',
    'ambient_groups.png',
    'intensity_over_time.gif',
    'ambient_intensity_over_time.gif'
}


# Expected CSV columns used by dashboard.html


EXPECTED_COLUMNS = {
    'descriptive_statistics.csv': [
        'Variable',
        'Count',
        'Minimum',
        'Maximum',
        'Mean',
        'Variance',
        'Standard Deviation',
        'Median',
        '25th Percentile',
        '75th Percentile',
        'IQR',
        'Skewness'
    ],

    'outlier_assessment.csv': [
        'Variable',
        'Count Assessed',
        'Q1',
        'Q3',
        'IQR',
        'Lower IQR Fence',
        'Upper IQR Fence',
        'Flagged Outliers',
        'Flagged Percentage',
        'Retained Observations',
        'Handling'
    ],

    'correlations.csv': [
        'Variable 1',
        'Variable 2',
        'Pearson Correlation'
    ],

    'group_comparisons.csv': [
        'Grouping',
        'Group',
        'Count',
        'Mean Intensity',
        'Standard Deviation'
    ],

    'scan_timeline.csv': [
        'scan_id',
        'timestamp_ns',
        'valid_points',
        'mean_range_m',
        'mean_intensity',
        'mean_ambient_light'
    ]
}


# ==========================================
# 7. HOME PAGE
# ==========================================

@app.route('/')
def home():

    return render_template(
        'home.html',
        name='Lenar Agustin',
        section='BSECE 1D'
    )


# ==========================================
# 8. ABOUT / RESEARCH PAGE
# ==========================================

@app.route('/about')
def about():

    return render_template('about.html')


# ==========================================
# 9. CONTACT / PROJECT INFORMATION
# ==========================================

@app.route('/contact')
def contact():

    return render_template('contact.html')


# ==========================================
# 10. USER REGISTRATION
# ==========================================

@app.route('/register', methods=['GET', 'POST'])
def register():

    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))

    form = RegisterForm()

    if form.validate_on_submit():

        email = form.email.data.strip().lower()

        existing_user = User.query.filter_by(
            email=email
        ).first()

        if existing_user:

            flash(
                'An account with this email already exists.',
                'warning'
            )

            return render_template(
                'register.html',
                form=form
            )

        hashed_password = generate_password_hash(
            form.password.data
        )

        new_user = User(
            email=email,
            password=hashed_password
        )

        try:

            db.session.add(new_user)
            db.session.commit()

            flash(
                'Account created successfully. You can now sign in.',
                'success'
            )

            return redirect(url_for('login'))

        except Exception:

            db.session.rollback()

            app.logger.exception(
                'Registration failed.'
            )

            flash(
                'An error occurred while creating your account.',
                'danger'
            )

    return render_template(
        'register.html',
        form=form
    )


# ==========================================
# 11. USER LOGIN
# ==========================================

@app.route('/login', methods=['GET', 'POST'])
def login():

    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))

    form = LoginForm()

    if form.validate_on_submit():

        email = form.email.data.strip().lower()

        user = User.query.filter_by(
            email=email
        ).first()

        if user and check_password_hash(
            user.password,
            form.password.data
        ):

            login_user(user)

            flash(
                'Welcome back. You are now signed in.',
                'success'
            )

            next_page = request.args.get('next')

            # Only allow redirects to local URLs.

            if next_page:

                parsed_url = urlsplit(next_page)

                if (
                    not parsed_url.scheme
                    and not parsed_url.netloc
                    and next_page.startswith('/')
                    and not next_page.startswith('//')
                ):
                    return redirect(next_page)

            return redirect(url_for('dashboard'))

        flash(
            'Invalid email or password.',
            'danger'
        )

    return render_template(
        'login.html',
        form=form
    )



# ==========================================
# 12. USER LOGOUT
# ==========================================

@app.route('/logout', methods=['POST'])
@login_required
def logout():

    logout_user()

    return render_template(
        'logout_success.html'
    )



# ==========================================
# 13. STUDENT MANAGEMENT
# ==========================================

@app.route('/students')
@login_required
def students():

    all_students = Student.query.order_by(
        Student.full_name.asc()
    ).all()

    return render_template(
        'students.html',
        students=all_students
    )


# ==========================================
# 14. ADD STUDENT
# ==========================================

@app.route('/add-student', methods=['POST'])
@login_required
def add_student():

    full_name = request.form.get(
        'full_name', ''
    ).strip()

    email = request.form.get(
        'email', ''
    ).strip().lower()

    if not full_name or not email:

        flash(
            'Please provide both a name and email address.',
            'warning'
        )

        return redirect(url_for('students'))

    existing_student = Student.query.filter_by(
        email=email
    ).first()

    if existing_student:

        flash(
            'A student with this email already exists.',
            'warning'
        )

        return redirect(url_for('students'))

    new_student = Student(
        full_name=full_name,
        email=email
    )

    try:

        db.session.add(new_student)
        db.session.commit()

        flash(
            'Student added successfully.',
            'success'
        )

    except Exception:

        db.session.rollback()

        app.logger.exception(
            'Unable to add student.'
        )

        flash(
            'Unable to add the student.',
            'danger'
        )

    return redirect(url_for('students'))


# ==========================================
# 15. DELETE STUDENT
# ==========================================

@app.route(
    '/delete-student/<int:id>',
    methods=['POST']
)
@login_required
def delete_student(id):

    student = db.session.get(Student, id)

    if student is None:

        flash(
            'Student record not found.',
            'warning'
        )

        return redirect(url_for('students'))

    try:

        db.session.delete(student)
        db.session.commit()

        flash(
            'Student deleted successfully.',
            'success'
        )

    except Exception:

        db.session.rollback()

        app.logger.exception(
            'Unable to delete student.'
        )

        flash(
            'Unable to delete the student.',
            'danger'
        )

    return redirect(url_for('students'))


# ==========================================
# 16. RESEARCH DASHBOARD
# ==========================================

@app.route('/dashboard')
@login_required
def dashboard():

    app.logger.info(
        'Dashboard requested by %s',
        current_user.email
    )

    app.logger.info(
        'Analysis directory: %s',
        RESULTS_FOLDER
    )

    try:

        # Check whether the analysis directory exists.

        if not os.path.isdir(RESULTS_FOLDER):

            raise FileNotFoundError(
                f'Analysis directory not found: {RESULTS_FOLDER}'
            )

        # Check required CSV files.

        missing_files = [
            filename
            for filename in EXPECTED_COLUMNS
            if not os.path.isfile(
                os.path.join(RESULTS_FOLDER, filename)
            )
        ]

        if missing_files:

            raise FileNotFoundError(
                'Missing analysis files: '
                + ', '.join(missing_files)
            )

        # Load and validate CSV files.

        analysis_data = {}

        for filename, expected_columns in EXPECTED_COLUMNS.items():

            file_path = os.path.join(
                RESULTS_FOLDER,
                filename
            )

            dataframe = pd.read_csv(file_path)

            missing_columns = [
                column
                for column in expected_columns
                if column not in dataframe.columns
            ]

            if missing_columns:

                raise ValueError(
                    f'{filename} is missing columns: '
                    + ', '.join(missing_columns)
                )

            analysis_data[filename] = dataframe

        # Prepare dashboard variables.

        statistics = analysis_data[
            'descriptive_statistics.csv'
        ]

        outliers = analysis_data[
            'outlier_assessment.csv'
        ]

        correlations = analysis_data[
            'correlations.csv'
        ]

        groups = analysis_data[
            'group_comparisons.csv'
        ]

        timeline = analysis_data[
            'scan_timeline.csv'
        ]

        # Render dashboard.

        return render_template(
            'dashboard.html',

            statistics=statistics.to_dict(
                orient='records'
            ),

            outliers=outliers.to_dict(
                orient='records'
            ),

            correlations=correlations.to_dict(
                orient='records'
            ),

            groups=groups.to_dict(
                orient='records'
            ),

            timeline=timeline.to_dict(
                orient='records'
            )
        )

    except Exception as error:

        app.logger.exception(
            'Dashboard loading or rendering failed.'
        )

        # Show the detailed error during local development.
        # Do not expose internal details in production.

        if app.debug:

            return (
                f'<h2>Dashboard Error</h2>'
                f'<pre>{str(error)}</pre>',
                500
            )

        flash(
            'The research dashboard could not be loaded. '
            'Please contact the administrator.',
            'danger'
        )

        return redirect(url_for('home'))


# ==========================================
# 17. PROTECTED ANALYSIS VISUALIZATIONS
# ==========================================

@app.route('/analysis-results/<path:filename>')
@login_required
def analysis_image(filename):

    if filename not in ALLOWED_ANALYSIS_FILES:

        return render_template(
            '404.html'
        ), 404

    file_path = os.path.join(
        RESULTS_FOLDER,
        filename
    )

    if not os.path.isfile(file_path):

        app.logger.warning(
            'Requested analysis image not found: %s',
            filename
        )

        return render_template(
            '404.html'
        ), 404

    return send_from_directory(
        RESULTS_FOLDER,
        filename
    )


# ==========================================
# 18. ERROR HANDLING
# ==========================================

@app.errorhandler(404)
def page_not_found(error):

    return render_template(
        '404.html'
    ), 404


# ==========================================
# 19. DATABASE CREATION
# ==========================================

with app.app_context():

    os.makedirs(
        app.instance_path,
        exist_ok=True
    )

    db.create_all()


# ==========================================
# 20. APPLICATION ENTRY POINT
# ==========================================

if __name__ == '__main__':

    app.run(
        debug=True
    )
